# pylint: disable=F841
"""
unit test for GAM

Author: Luca Puggini

Created on 08/07/2015
"""
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.linalg import block_diag
from scipy.special import gammaln, xlogy

from statsmodels.formula._manager import FormulaManager
from statsmodels.gam.gam_cross_validation.cross_validators import KFold
from statsmodels.gam.gam_cross_validation.gam_cross_validation import (
    MultivariateGAMCV,
    MultivariateGAMCVPath,
    _split_train_test_smoothers,
)
from statsmodels.gam.gam_penalties import MultivariateGamPenalty, UnivariateGamPenalty
from statsmodels.gam.generalized_additive_model import (
    GLMGam,
    LogitGam,
    make_augmented_matrix,
    penalized_wls,
)
from statsmodels.gam.smooth_basis import (
    BSplines,
    CubicSplines,
    CyclicCubicSplines,
    GenericSmoothers,
    PolynomialSmoother,
    UnivariateCubicSplines,
    UnivariatePolynomialSmoother,
)
from statsmodels.genmod.families.family import (
    Binomial,
    Gamma,
    Gaussian,
    InverseGaussian,
    Poisson,
)
from statsmodels.genmod.families.links import Log
from statsmodels.genmod.generalized_linear_model import GLM, lm
from statsmodels.iolib.summary import Summary
from statsmodels.tools.linalg import matrix_sqrt
from statsmodels.tools.sm_exceptions import (
    MissingDataError,
    PerfectSeparationWarning,
    SingularMatrixWarning,
)

sigmoid = np.vectorize(lambda x: 1.0 / (1.0 + np.exp(-x)))


def test_api():
    # The api module exposes the documented classes
    from statsmodels.gam import api

    assert api.GLMGam is GLMGam
    assert api.BSplines is BSplines
    assert api.CyclicCubicSplines is CyclicCubicSplines
    assert api.MultivariateGAMCVPath is MultivariateGAMCVPath
    assert sorted(api.__all__) == [
        "BSplines",
        "CyclicCubicSplines",
        "GLMGam",
        "MultivariateGAMCVPath",
    ]


def polynomial_sample_data():
    """A polynomial of degree 4

    poly = ax^4 + bx^3 + cx^2 + dx + e
    second der = 12ax^2 + 6bx + 2c
    integral from -1 to 1 of second der^2 is
        (288 a^2)/5 + 32 a c + 8 (3 b^2 + c^2)
    the gradient of the integral is der
        [576*a/5 + 32 * c, 48*b, 32*a + 16*c, 0, 0]

    Returns
    -------
    poly : smoother instance
    y : ndarray
        generated function values, demeaned
    """
    n = 10000
    x = np.linspace(-1, 1, n)
    y = 2 * x**3 - x
    y -= y.mean()

    degree = [4]
    pol = PolynomialSmoother(x, degree)

    return pol, y


def integral(params):
    d, c, b, a = params
    itg = (288 * a**2) / 5 + (32 * a * c) + 8 * (3 * b**2 + c**2)
    itg /= 2
    return itg


def grad(params):
    d, c, b, a = params
    grd = np.array([576 * a / 5 + 32 * c, 48 * b, 32 * a + 16 * c, 0])
    grd = grd[::-1]
    return grd / 2


def hessian(params):
    hess = np.array([[576 / 5, 0, 32, 0], [0, 48, 0, 0], [32, 0, 16, 0], [0, 0, 0, 0]])
    return hess / 2


def cost_function(params, pol, y, alpha):
    # this should be the MSE or log likelihood value
    lin_pred = np.dot(pol.basis, params)
    gaussian = Gaussian()
    expval = gaussian.link.inverse(lin_pred)
    loglike = gaussian.loglike(y, expval)

    # this is the vale of the GAM penalty. For the example polynomial
    itg = integral(params)

    # return the cost function of the GAM for the given polynomial
    return loglike - alpha * itg, loglike, itg


def test_gam_penalty():
    """
    test the func method of the gam penalty
    :return:
    """
    rs = np.random.RandomState(9993431)
    pol, y = polynomial_sample_data()
    univ_pol = pol.smoothers[0]
    alpha = 1
    gp = UnivariateGamPenalty(alpha=alpha, univariate_smoother=univ_pol)

    for _ in range(10):
        params = rs.randint(-2, 2, 4)
        gp_score = gp.func(params)
        itg = integral(params)
        assert_allclose(gp_score, itg, atol=1.0e-1)


def test_gam_gradient():
    # test the gam gradient for the example polynomial
    pol, y = polynomial_sample_data()

    alpha = 1
    smoother = pol.smoothers[0]
    gp = UnivariateGamPenalty(alpha=alpha, univariate_smoother=smoother)

    for _ in range(10):
        params = np.array([1, 1, 1, 1])
        gam_grad = gp.deriv(params)
        grd = grad(params)

        assert_allclose(gam_grad, grd, rtol=1.0e-2, atol=1.0e-2)


def test_gam_hessian():
    # test the deriv2 method of the gam penalty
    rs = np.random.RandomState(1)
    pol, y = polynomial_sample_data()
    univ_pol = pol.smoothers[0]
    alpha = 1
    gp = UnivariateGamPenalty(alpha=alpha, univariate_smoother=univ_pol)

    for _ in range(10):
        params = rs.randint(-2, 2, 5)
        gam_der2 = gp.deriv2(params)
        hess = hessian(params)
        hess = np.flipud(hess)
        hess = np.fliplr(hess)
        assert_allclose(gam_der2, hess, atol=1.0e-13, rtol=1.0e-3)


def test_approximation():
    rs = np.random.RandomState(1)
    poly, y = polynomial_sample_data()
    alpha = 1
    for _ in range(10):
        params = rs.uniform(-1, 1, 4)
        cost, err, itg = cost_function(params, poly, y, alpha)
        glm_gam = GLMGam(y, smoother=poly, alpha=alpha)
        # TODO: why do we need pen_weight=1
        gam_loglike = glm_gam.loglike(params, scale=1, pen_weight=1)
        assert_allclose(err - itg, cost, rtol=1e-10)
        assert_allclose(gam_loglike, cost, rtol=0.1)


def test_gam_glm():
    cur_dir = Path(__file__).resolve().parent
    file_path = Path(cur_dir).joinpath("results", "prediction_from_mgcv.csv")
    data_from_r = pd.read_csv(file_path)
    # dataset used to train the R model
    x = data_from_r.x.values
    y = data_from_r.y.values

    df = [10]
    degree = [3]
    bsplines = BSplines(x, degree=degree, df=df, include_intercept=True)
    # y_mgcv is obtained from R with the following code
    # g = gam(y~s(x, k = 10, bs = "cr"), data = data, scale = 80)
    y_mgcv = np.asarray(data_from_r.y_est)

    alpha = 0.1  # chosen by trial and error

    glm_gam = GLMGam(y, smoother=bsplines, alpha=alpha)
    res_glm_gam = glm_gam.fit(method="bfgs", max_start_irls=0, disp=1, maxiter=10000)
    y_gam0 = np.dot(bsplines.basis, res_glm_gam.params)
    y_gam = np.asarray(res_glm_gam.fittedvalues)
    assert_allclose(y_gam, y_gam0, rtol=1e-10)

    # plt.plot(x, y_gam, '.', label='gam')
    # plt.plot(x, y_mgcv, '.', label='mgcv')
    # plt.plot(x, y, '.', label='y')
    # plt.legend()
    # plt.show()

    assert_allclose(y_gam, y_mgcv, atol=1.0e-2)


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    cur_dir = Path(__file__).resolve().parent
    file_path = Path(cur_dir).joinpath("results", "prediction_from_mgcv.csv")
    data_from_r = pd.read_csv(file_path)
    x = data_from_r.x.values
    y = data_from_r.y.values

    bsplines = BSplines(x, degree=[3], df=[10], include_intercept=True)
    glm_gam = GLMGam(y, smoother=bsplines, alpha=0.1)
    res = glm_gam.fit(method="bfgs", max_start_irls=0, disp=1, maxiter=10000)

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


def test_gam_discrete():
    cur_dir = Path(__file__).resolve().parent
    file_path = Path(cur_dir).joinpath("results", "prediction_from_mgcv.csv")
    data_from_r = pd.read_csv(file_path)
    # dataset used to train the R model
    x = data_from_r.x.values
    y = data_from_r.ybin.values

    df = [10]
    degree = [5]
    bsplines = BSplines(x, degree=degree, df=df, include_intercept=True)

    # y_mgcv is obtained from R with the following code
    # g = gam(y~s(x, k = 10, bs = "cr"), data = data, scale = 80)
    y_mgcv = data_from_r.ybin_est

    alpha = 0.00002
    # gp = UnivariateGamPenalty(alpha=alpha, univariate_smoother=bsplines)
    # lg_gam = LogitGam(y, bsplines.basis, penal=gp)
    #
    lg_gam = LogitGam(y, bsplines, alpha=alpha)
    res_lg_gam = lg_gam.fit(maxiter=10000)
    y_gam = np.dot(bsplines.basis, res_lg_gam.params)
    y_gam = sigmoid(y_gam)
    y_mgcv = sigmoid(y_mgcv)

    # plt.plot(x, y_gam, label='gam')
    # plt.plot(x, y_mgcv, label='mgcv')
    # plt.plot(x, y, '.', label='y')
    # plt.ylim(-0.4, 1.4)
    # plt.legend()
    # plt.show()

    assert_allclose(y_gam, y_mgcv, rtol=1.0e-10, atol=1.0e-1)


@pytest.mark.parametrize("alpha", [0.5, [0.5], np.array([0.5])])
def test_logitgam_penalized_loglike(alpha):
    # The penalized log-likelihood is the Logit log-likelihood on the spline
    # basis minus alpha * p' S p, for a scalar alpha or one alpha per smooth
    # term, at any params
    from statsmodels.discrete.discrete_model import Logit

    x = np.linspace(-2, 2, 60)
    y = (np.sin(2 * x) + 0.3 * np.cos(7 * x) > 0).astype(float)
    bsplines = BSplines(x, df=[6], degree=[3], include_intercept=True)
    model = LogitGam(y, bsplines, alpha=alpha)
    logit = Logit(y, bsplines.basis)
    s = bsplines.smoothers[0].cov_der2
    rng = np.random.default_rng(20261214)
    for _ in range(3):
        params = rng.standard_normal(bsplines.dim_basis)
        penalty = 0.5 * params @ s @ params
        assert_allclose(
            model.loglike(params), logit.loglike(params) - penalty, rtol=1e-12
        )
        assert_allclose(
            model.score(params), logit.score(params) - 2 * 0.5 * s @ params, rtol=1e-12
        )


@pytest.mark.parametrize("alpha", [0.001, 0.1, 10])
def test_logitgam_mgcv(alpha):
    # see results/generate_results_logit_gam.R
    # mgcv minimizes -2 loglik + sp b'S b, sp = 2 alpha. The standard errors
    # are those of the Bayesian covariance Vp of mgcv, not of Ve.
    results_dir = Path(__file__).resolve().parent / "results"
    data = pd.read_csv(results_dir / "prediction_from_mgcv.csv")
    expected = pd.read_csv(results_dir / "results_logit_gam.csv")
    expected = expected.loc[expected["case"] == f"gam_{alpha}", "value"].to_numpy()
    params, bse, (loglik, penalized) = np.split(expected, [8, 16])
    x = data["x"].to_numpy()
    bsplines = BSplines(x, df=[8], degree=[3], include_intercept=True)
    mod = LogitGam(data["ybin"].to_numpy(), bsplines, alpha=alpha)
    res = mod.fit(disp=0, maxiter=1000, gtol=1e-8)
    assert_allclose(res.params, params, rtol=1e-5)
    assert_allclose(res.bse, bse, rtol=1e-5)
    # llf includes the penalty
    assert_allclose(res.llf, penalized, rtol=1e-9)
    assert_allclose(mod.loglike(res.params, pen_weight=0), loglik, rtol=1e-6)


def multivariate_sample_data(seed=1):
    n = 1000
    x1 = np.linspace(-1, 1, n)
    rs = np.random.RandomState(seed)
    x2 = 1 + np.sort(rs.standard_normal(n))
    x = np.vstack([x1, x2]).T
    y = x1 * x1 * x1 + x2 + rs.normal(0, 0.01, n)
    degree1 = 4
    degree2 = 3
    degrees = [degree1, degree2]
    pol = PolynomialSmoother(x, degrees)
    return x, y, pol


def test_multivariate_penalty():
    alphas = [1, 2]
    weights = [1, 1]
    rs = np.random.RandomState(1)
    x, y, pol = multivariate_sample_data()

    univ_pol1 = UnivariatePolynomialSmoother(x[:, 0], degree=pol.degrees[0])
    univ_pol2 = UnivariatePolynomialSmoother(x[:, 1], degree=pol.degrees[1])

    gp1 = UnivariateGamPenalty(alpha=alphas[0], univariate_smoother=univ_pol1)
    gp2 = UnivariateGamPenalty(alpha=alphas[1], univariate_smoother=univ_pol2)
    with pytest.warns(UserWarning, match="weights is currently ignored"):
        mgp = MultivariateGamPenalty(
            multivariate_smoother=pol, alpha=alphas, weights=weights
        )

    for _ in range(10):
        params1 = rs.randint(-3, 3, pol.smoothers[0].dim_basis)
        params2 = rs.randint(-3, 3, pol.smoothers[1].dim_basis)
        params = np.concatenate([params1, params2])
        c1 = gp1.func(params1)
        c2 = gp2.func(params2)
        c = mgp.func(params)
        assert_allclose(c, c1 + c2, atol=1.0e-10, rtol=1.0e-10)

        d1 = gp1.deriv(params1)
        d2 = gp2.deriv(params2)
        d12 = np.concatenate([d1, d2])
        d = mgp.deriv(params)
        assert_allclose(d, d12)

        h1 = gp1.deriv2(params1)
        h2 = gp2.deriv2(params2)
        h12 = block_diag(h1, h2)
        h = mgp.deriv2(params)
        assert_allclose(h, h12)


@pytest.mark.parametrize("alpha_in", ["default", "argument"])
def test_gam_penalty_alpha(alpha_in):
    # The penalty is alpha * p' S p / nobs with S the penalty matrix of the
    # smooth term. alpha is the default of the instance or the argument of
    # each method, which replaces the default.
    x, _, pol = multivariate_sample_data()
    alphas = [1.5, 0.25]
    start_idx = 2
    nobs = x.shape[0]
    s_all = [smoother.cov_der2 for smoother in pol.smoothers]
    rng = np.random.default_rng(20261214)
    params = rng.standard_normal(start_idx + pol.dim_basis)
    if alpha_in == "default":
        kwds = {}
        mgp = MultivariateGamPenalty(pol, alpha=alphas, start_idx=start_idx)
        gp = UnivariateGamPenalty(pol.smoothers[0], alpha=alphas[0])
    else:
        kwds = {"alpha": alphas}
        mgp = MultivariateGamPenalty(pol, alpha=[100.0, 100.0], start_idx=start_idx)
        gp = UnivariateGamPenalty(pol.smoothers[0], alpha=100.0)

    penalty = block_diag(np.zeros((2, 2)), alphas[0] * s_all[0], alphas[1] * s_all[1])
    assert_allclose(mgp.penalty_matrix(**kwds), penalty, rtol=1e-13)
    assert_allclose(mgp.func(params, **kwds), params @ penalty @ params / nobs, rtol=1e-12)
    assert_allclose(mgp.deriv(params, **kwds), 2 * penalty @ params / nobs, rtol=1e-12)
    assert_allclose(mgp.deriv2(params, **kwds), 2 * penalty / nobs, rtol=1e-13)

    kwds = {k: v[0] for k, v in kwds.items()}
    p0 = params[mgp.mask[0]]
    s0 = alphas[0] * s_all[0]
    assert_allclose(gp.penalty_matrix(**kwds), s0, rtol=1e-13)
    assert_allclose(gp.func(p0, **kwds), p0 @ s0 @ p0 / nobs, rtol=1e-12)
    assert_allclose(gp.deriv(p0, **kwds), 2 * s0 @ p0 / nobs, rtol=1e-12)
    assert_allclose(gp.deriv2(p0, **kwds), 2 * s0 / nobs, rtol=1e-13)


def test_glmgam_alpha_length_mismatch():
    x, y, pol = multivariate_sample_data()
    with pytest.raises(ValueError, match=r"len\(smoothers\)=2, len\(alphas\)=3"):
        GLMGam(y, smoother=pol, alpha=[1.0, 2.0, 3.0])


def test_generic_smoother():
    x, y, poly = multivariate_sample_data()
    alphas = [0.4, 0.7]
    weights = [1, 1]  # noqa: F841

    gs = GenericSmoothers(poly.x, poly.smoothers)
    gam_gs = GLMGam(y, smoother=gs, alpha=alphas)
    gam_gs_res = gam_gs.fit()

    gam_poly = GLMGam(y, smoother=poly, alpha=alphas)
    gam_poly_res = gam_poly.fit()

    assert_allclose(gam_gs_res.params, gam_poly_res.params)


def test_multivariate_gam_1d_data():
    cur_dir = Path(__file__).resolve().parent
    file_path = Path(cur_dir).joinpath("results", "prediction_from_mgcv.csv")
    data_from_r = pd.read_csv(file_path)
    # dataset used to train the R model
    x = data_from_r.x.values
    y = data_from_r.y

    df = [10]
    degree = [3]
    bsplines = BSplines(x, degree=degree, df=df)
    # y_mgcv is obtained from R with the following code
    # g = gam(y~s(x, k = 10, bs = "cr"), data = data, scale = 80)
    y_mgcv = data_from_r.y_est

    # alpha is by manually adjustment to reduce discrepancy in fittedvalues
    alpha = [0.0168 * 0.0251 / 2 * 500]
    _ = MultivariateGamPenalty(bsplines, alpha=alpha)

    glm_gam = GLMGam(y, exog=np.ones((len(y), 1)), smoother=bsplines, alpha=alpha)
    # "nm" converges to a different params, "bfgs" params are close to pirls
    # res_glm_gam = glm_gam.fit(method='nm', max_start_irls=0,
    #                           disp=1, maxiter=10000, maxfun=5000)
    res_glm_gam = glm_gam.fit(method="pirls", max_start_irls=0, disp=1, maxiter=10000)
    y_gam = res_glm_gam.fittedvalues

    # plt.plot(x, y_gam, '.', label='gam')
    # plt.plot(x, y_mgcv, '.', label='mgcv')
    # plt.plot(x, y, '.', label='y')
    # plt.legend()
    # plt.show()

    assert_allclose(y_gam, y_mgcv, atol=0.01)


def test_multivariate_gam_cv():
    # SMOKE test
    # no test is performed. It only checks that there is not any runtime error

    def cost(x1, x2):
        return np.linalg.norm(x1 - x2) / len(x1)

    cur_dir = Path(__file__).resolve().parent
    file_path = Path(cur_dir).joinpath("results", "prediction_from_mgcv.csv")
    data_from_r = pd.read_csv(file_path)
    # dataset used to train the R model
    x = data_from_r.x.values
    y = data_from_r.y.values

    df = [10]
    degree = [5]
    bsplines = BSplines(x, degree=degree, df=df)
    # y_mgcv is obtained from R with the following code
    # g = gam(y~s(x, k = 10, bs = "cr"), data = data, scale = 80)

    alphas = [0.0251]
    alphas = [2]
    cv = KFold(3)

    gp = MultivariateGamPenalty(bsplines, alpha=alphas)  # noqa: F841
    gam_cv = MultivariateGAMCV(
        smoother=bsplines,
        alphas=alphas,
        gam=GLMGam,
        cost=cost,
        endog=y,
        exog=None,
        cv_iterator=cv,
    )
    gam_cv_res = gam_cv.fit()  # noqa: F841


def test_select_penweight_before_fit():
    # select_penweight can be used to choose alpha before the model is fit.
    # It gives the alpha of a model that was fit and leaves the model
    # without a scale. Before, it raised AttributeError.
    rng = np.random.default_rng(20261214)
    nobs = 100
    x = np.linspace(0, 1, nobs)
    y = np.sin(2 * np.pi * x) + rng.normal(0, 0.3, nobs)
    smoother = BSplines(x, df=[10], degree=[3], constraints="center")
    exog = np.ones((nobs, 1))

    model_fit = GLMGam(y, exog, smoother=smoother, alpha=[1.0])
    model_fit.fit()
    scale = model_fit.scale
    expected = model_fit.select_penweight(criterion="gcv", method="nm", disp=False)

    model = GLMGam(y, exog, smoother=smoother, alpha=[1.0])
    alpha, fit_res, history = model.select_penweight(
        criterion="gcv", method="nm", disp=False
    )
    assert_allclose(alpha, expected[0], rtol=1e-12)
    assert_allclose(fit_res[1], expected[1][1], rtol=1e-12)
    assert_allclose(history["alpha"], expected[2]["alpha"], rtol=1e-12)
    assert not hasattr(model, "scale")
    assert model.alpha == [1.0]
    # the scale of the model that was fit is restored
    assert_allclose(model_fit.scale, scale, rtol=1e-15)


def test_multivariate_gam_cv_path():
    def sample_metric(y1, y2):
        return np.linalg.norm(y1 - y2) / len(y1)

    cur_dir = Path(__file__).resolve().parent
    file_path = Path(cur_dir).joinpath("results", "prediction_from_mgcv.csv")

    data_from_r = pd.read_csv(file_path)

    # dataset used to train the R model
    x = data_from_r.x.values
    y = data_from_r.y.values
    se_from_mgcv = data_from_r.y_est_se  # noqa: F841
    y_mgcv = data_from_r.y_mgcv_gcv  # noqa: F841

    df = [10]
    degree = [6]

    bsplines = BSplines(x, degree=degree, df=df, include_intercept=True)

    gam = GLMGam
    alphas = [np.linspace(0, 2, 10)]
    k = 3
    rs = np.random.RandomState(4212121)
    cv = KFold(k_folds=k, shuffle=True, rng=rs)

    # Note: kfold cv uses random shuffle
    gam_cv = MultivariateGAMCVPath(
        smoother=bsplines,
        alphas=alphas,
        gam=gam,
        cost=sample_metric,
        endog=y,
        exog=None,
        cv_iterator=cv,
    )
    gam_cv_res = gam_cv.fit()  # noqa: F841

    glm_gam = GLMGam(y, smoother=bsplines, alpha=gam_cv.alpha_cv)
    res_glm_gam = glm_gam.fit(method="irls", max_start_irls=0, disp=1, maxiter=10000)
    y_est = res_glm_gam.predict(bsplines.basis)

    # plt.plot(x, y, '.', label='y')
    # plt.plot(x, y_est, '.', label='y est')
    # plt.plot(x, y_mgcv, '.', label='y mgcv')
    # plt.legend()
    # plt.show()

    # The test compares to result obtained with GCV and not KFOLDS CV.
    # This is because MGCV does not support KFOLD CV
    assert_allclose(data_from_r.y_mgcv_gcv, y_est, atol=1.0e-1, rtol=1.0e-1)

    # Note: kfold cv uses random shuffle
    rs = np.random.RandomState(123)
    alpha_cv, res_cv = glm_gam.select_penweight_kfold(alphas=alphas, k_folds=3, rng=rs)
    assert_allclose(alpha_cv, gam_cv.alpha_cv, rtol=1e-12)


def _gam_one_smooth_data():
    rng = np.random.default_rng(20261214)
    nobs = 100
    x = np.sort(rng.uniform(-1, 1, nobs))
    y = np.sin(3 * x) + rng.normal(0, 0.3, nobs)
    smoother = BSplines(x, df=[10], degree=[3], constraints="center")
    return y, np.ones((nobs, 1)), smoother


@pytest.mark.parametrize("method", ["nm", "minimize"])
def test_select_penweight_methods(method):
    # The optimizers find the minimum of the criterion, which is checked on
    # a grid of log(alpha) with spacing 0.2, at an interior point of the
    # grid. Each evaluation of the criterion is recorded in the history and
    # the model is left unchanged.
    y, exog, smoother = _gam_one_smooth_data()
    log_alpha = np.linspace(-6, 6, 61)
    gcv = np.array(
        [
            GLMGam(y, exog, smoother=smoother, alpha=[np.exp(a)]).fit().gcv
            for a in log_alpha
        ]
    )
    imin = np.argmin(gcv)
    assert 0 < imin < len(log_alpha) - 1

    model = GLMGam(y, exog, smoother=smoother, alpha=[1.0])
    model.fit()
    scale = model.scale
    kwds = {"disp": False} if method == "nm" else {}
    alpha, fit_res, history = model.select_penweight(
        criterion="gcv", start_params=np.array([1.0]), method=method, **kwds
    )
    assert log_alpha[imin - 1] < np.log(alpha[0]) < log_alpha[imin + 1]
    gcv_opt = GLMGam(y, exog, smoother=smoother, alpha=alpha).fit().gcv
    assert gcv_opt <= gcv[imin]
    if method == "nm":
        assert isinstance(fit_res, tuple)
        nfev = fit_res[3]
    else:
        nfev = fit_res.nfev
    assert len(history["alpha"]) == nfev
    assert len(history["params"]) == nfev
    # the first evaluation is at start_params
    assert_allclose(history["alpha"][0], [1.0], rtol=1e-12)
    assert model.alpha == [1.0]
    assert_allclose(model.scale, scale, rtol=1e-15)


def test_select_penweight_invalid_method():
    y, exog, smoother = _gam_one_smooth_data()
    model = GLMGam(y, exog, smoother=smoother, alpha=[1.0])
    model.fit()
    with pytest.raises(ValueError, match="method not recognized"):
        model.select_penweight(method="bfgs")


def test_select_penweight_basinhopping_smallest_criterion():
    # basinhopping keeps the result of a local minimization only if it reports
    # success. With at most 5 Nelder-Mead iterations none does, so fit_res is
    # the first local minimization, and later fits have a smaller criterion.
    # The alpha with the smallest criterion of all fits is returned.
    y, exog, smoother = _gam_one_smooth_data()
    model = GLMGam(y, exog, smoother=smoother, alpha=[1.0])
    minimizer_kwargs = {"method": "Nelder-Mead", "options": {"maxiter": 5}}
    alpha, fit_res, history = model.select_penweight(
        criterion="gcv",
        minimizer_kwargs=minimizer_kwargs,
        niter=5,
        rng=np.random.default_rng(20261220),
    )
    criterion = np.array(history["criterion"])
    i_best = np.argmin(criterion)
    assert criterion[i_best] < fit_res.fun
    assert_allclose(alpha, history["alpha"][i_best], rtol=1e-12)
    gcv = GLMGam(y, exog, smoother=smoother, alpha=alpha).fit().gcv
    assert_allclose(gcv, criterion[i_best], rtol=1e-8)


def _gam_autos(family):
    # the GAM of the example in the documentation
    path = Path(__file__).parent / "results" / "autos.csv"
    data = pd.read_csv(path)[["city_mpg", "fuel", "drive", "weight", "hp"]].dropna()
    smoother = BSplines(data[["weight", "hp"]], df=[12, 10], degree=[3, 3])
    return GLMGam.from_formula(
        "city_mpg ~ fuel + drive",
        data=data,
        smoother=smoother,
        alpha=[1.0, 1.0],
        family=family,
    )


def test_select_penweight_grid_start():
    # The AIC of the Poisson GAM is flat around alpha = 1, and Nelder-Mead
    # from there stops at once. The search starts from the best alpha of a grid
    # and finds the weights that minimize the AIC, the weights from
    # mgcv in TestGAMMPGBSPoisson of test_penalized.py.
    model = _gam_autos(Poisson())
    alpha, fit_res, history = model.select_penweight(method="nm", disp=False)
    assert_allclose(alpha, [8283989284.5829611, 14628207.58927821], rtol=5e-4)
    _, fit_res_one, _ = model.select_penweight(
        start_params=np.ones(2), method="nm", disp=False
    )
    assert fit_res[1] < fit_res_one[1] - 20
    # history has the 15 fits for both smooths together, 15 for each smooth,
    # and those of the search, which starts from the best alpha of the grid
    n_grid = 45
    assert len(history["criterion"]) == n_grid + fit_res[3]
    i_best = np.argmin(history["criterion"][:n_grid])
    assert_allclose(history["alpha"][n_grid], history["alpha"][i_best], rtol=1e-12)
    # The grid is around the scale alpha, where alpha times the mean
    # diagonal of the penalty matrix is the mean diagonal of X'WX. For the
    # Poisson log link W is mu, at the starting mu (y + mean(y)) / 2.
    y = model.endog
    mu = (y + y.mean()) / 2
    alpha_scale = []
    for smoother in model.smoother.smoothers:
        xwx_diag = np.sum(mu[:, None] * smoother.basis**2, axis=0)
        alpha_scale.append(xwx_diag.mean() / np.diag(smoother.cov_der2).mean())
    grid = np.log(np.array(history["alpha"][:n_grid]) / alpha_scale)
    steps = np.arange(-12, 17, 2)
    assert_allclose(grid[:15], np.column_stack([steps, steps]), atol=1e-10)
    assert_allclose(grid[15:30, 0], steps, atol=1e-10)
    assert_allclose(grid[30:, 1], steps, atol=1e-10)
    # one smooth changes and the other one is at its best value
    assert np.ptp(grid[15:30, 1]) < 1e-10
    assert np.ptp(grid[30:, 0]) < 1e-10


def test_select_penweight_two_minima():
    # The BIC of this Poisson GAM has two minima, and the searches from alpha
    # equal to 1 and from the scale alpha both end at the higher one, with an
    # alpha of 128431. Reference: minimum over log(alpha) of the BIC of
    # mgcv::gam fits (mgcv 1.9.4) with the same knots.
    path = Path(__file__).parent / "results" / "autos.csv"
    data = pd.read_csv(path).dropna(
        subset=["city_mpg", "fuel", "drive", "weight", "hp"]
    )
    kwds = {"df": [10], "degree": [3], "include_intercept": True}
    knots = BSplines(data["hp"].to_numpy(dtype=float), **kwds).smoothers[0].knots
    data = data.dropna(subset=["price"])
    endog = np.round(data["price"].to_numpy() / 1000)
    smoother = BSplines(
        data["hp"].to_numpy(dtype=float),
        constraints="center",
        knot_kwds=[{"all_knots": knots}],
        **kwds,
    )
    exog = np.ones((len(endog), 1))
    model = GLMGam(endog, exog, smoother=smoother, alpha=1, family=Poisson())
    alpha, fit_res, _ = model.select_penweight("bic", method="nm", disp=False)
    assert_allclose(alpha, [4056970], rtol=1e-3)
    assert_allclose(fit_res[1], 1108.61, atol=0.005)


@pytest.mark.parametrize("start", [1e6, 1_000_000, [1e6]])
def test_select_penweight_scalar_start(start):
    # a scalar is the starting value of every smooth, and there is no grid
    model = _gam_autos(Gaussian())
    kwds = {"method": "nm", "disp": False}
    alpha, fit_res, history = model.select_penweight(start_params=start, **kwds)
    expected = model.select_penweight(start_params=np.array([1e6, 1e6]), **kwds)
    assert_allclose(history["alpha"][0], [1e6, 1e6], rtol=1e-12)
    assert len(history["alpha"]) == fit_res[3]
    assert_allclose(alpha, expected[0], rtol=1e-12)
    assert alpha[0] != alpha[1]


def test_select_penweight_alpha_limit():
    # alpha is limited to exp(20) times the scale alpha, at which alpha times
    # the penalty matrix has the same mean diagonal as X'WX on the columns of
    # the smooth, with W = 1 for the Gaussian family.
    y, exog, smoother = _gam_one_smooth_data()
    s_diag = np.diag(smoother.smoothers[0].cov_der2)
    alpha_scale = np.mean(np.sum(smoother.basis**2, axis=0)) / np.mean(s_diag)
    alpha_max = alpha_scale * np.exp(20)
    model = GLMGam(y, exog, smoother=smoother, alpha=[1.0])
    alpha, fit_res, history = model.select_penweight(
        criterion="gcv", start_params=np.array([1e50]), method="nm", disp=False
    )
    assert_allclose(history["alpha"][0], [alpha_max], rtol=1e-12)
    assert np.max(history["alpha"]) <= alpha_max * (1 + 1e-12)
    assert_allclose(alpha, [alpha_max], rtol=1e-12)


# the default link of the Gamma family warns that it is not safe
@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
@pytest.mark.parametrize("criterion", ["bic", "gcv"])
def test_select_penweight_unsafe_link(criterion):
    # The mean of the Gamma family with its default inverse link can be
    # negative at the params of the previous alpha. The search stopped with a
    # MissingDataError, or selected an alpha whose criterion came from a fit
    # with a negative mean, such as a gcv of -41.
    path = Path(__file__).parent / "results" / "autos.csv"
    data = pd.read_csv(path)[["price", "hp"]].dropna()
    endog = np.round(data["price"] / 1000)

    def make_model(alpha):
        smoother = BSplines(
            data[["hp"]],
            df=[10],
            degree=[3],
            constraints="center",
            include_intercept=True,
        )
        exog = np.ones((len(endog), 1))
        return GLMGam(endog, exog, smoother=smoother, alpha=alpha, family=Gamma())

    model = make_model([1.0])
    alpha, _, history = model.select_penweight(criterion, rng=np.random.default_rng(3))

    # every criterion of the search is the one of a fit at that alpha
    assert np.min(history["criterion"]) > 0
    value = getattr(make_model(alpha).fit(), criterion)
    assert_allclose(value, np.min(history["criterion"]), rtol=1e-12)
    # and the selected alpha is a minimum
    for factor in [0.5, 2.0]:
        assert value < getattr(make_model(factor * alpha).fit(), criterion)


def test_select_penweight_scale_alpha_zero_penalty():
    # The scale alpha uses the columns of a smooth with a nonzero penalty.
    # The penalty matrix of a linear polynomial is zero, so its scale alpha
    # is 1. The penalty of a quadratic polynomial is zero for x, so its scale
    # alpha uses only the column of x**2. W is the frequency weights for the
    # Gaussian family.
    rng = np.random.default_rng(20261220)
    nobs = 100
    x = rng.uniform(0, 1, (nobs, 2))
    y = 2 * x[:, 0] + x[:, 1] ** 2 + rng.normal(0, 0.3, nobs)
    freq_weights = rng.integers(1, 4, nobs).astype(float)
    smoother = PolynomialSmoother(x, degrees=[1, 2])
    model = GLMGam(
        y,
        np.ones((nobs, 1)),
        smoother=smoother,
        alpha=[1.0, 1.0],
        freq_weights=freq_weights,
    )
    _, _, history = model.select_penweight(method="nm", disp=False)
    quadratic = smoother.smoothers[1]
    xwx = np.sum(freq_weights * quadratic.basis[:, 1] ** 2)
    alpha_scale = xwx / quadratic.cov_der2[1, 1]
    alphas = np.asarray(history["alpha"])
    # the seventh value of the grid is the scale alpha of both smooths
    assert_allclose(alphas[6], [1.0, alpha_scale], rtol=1e-12)


def test_select_penweight_kfold_cost_cv_iterator():
    # The cross-validation error of each alpha is the mean of the cost over
    # the folds of the penalized least squares fits on the training rows.
    # The penalty matrix 2 * alpha * S is that of the smooth term of the full
    # data, and the constant is not penalized.
    y, exog, smoother = _gam_one_smooth_data()
    model = GLMGam(y, exog, smoother=smoother, alpha=[1.0])
    alphas = [np.array([0.01, 1.0, 100.0])]

    def cost(endog, fitted):
        return np.mean(np.abs(endog - fitted))

    alpha_cv, res_cv = model.select_penweight_kfold(
        alphas=alphas, cost=cost, cv_iterator=KFold(k_folds=4)
    )

    x = np.column_stack([exog, smoother.basis])
    penalty = block_diag(np.zeros((1, 1)), smoother.smoothers[0].cov_der2)
    errors = np.zeros((3, 4))
    for i, alpha in enumerate(alphas[0]):
        for j, (train, test) in enumerate(KFold(k_folds=4).split(x)):
            xtr = x[train]
            params = np.linalg.solve(xtr.T @ xtr + 2 * alpha * penalty, xtr.T @ y[train])
            errors[i, j] = cost(y[test], x[test] @ params)
    assert_allclose(res_cv.cv_error, errors.mean(1), rtol=1e-8)
    assert_allclose(res_cv.cv_std, errors.std(1), rtol=1e-6)
    assert_allclose(alpha_cv, [alphas[0][np.argmin(errors.mean(1))]], rtol=1e-15)


@pytest.mark.parametrize("smoother_class", [CubicSplines, CyclicCubicSplines])
def test_select_penweight_kfold_cubic_splines(smoother_class):
    # These smoothers do not have derivatives of the basis, which raised
    # TypeError. The CV error of each alpha is that of penalized least squares
    # on the training rows with the penalty matrix of the full data.
    y, exog, _ = _gam_one_smooth_data()
    rng = np.random.default_rng(20261225)
    x_smooth = rng.uniform(-1, 1, (len(y), 2))
    smoother = smoother_class(x_smooth, df=[6, 5], constraints="center")
    model = GLMGam(y, exog, smoother=smoother, alpha=[1.0, 1.0])
    alphas = [np.array([0.01, 1.0]), np.array([0.1, 10.0])]

    alpha_cv, res_cv = model.select_penweight_kfold(
        alphas=alphas, cv_iterator=KFold(k_folds=4)
    )

    x = np.column_stack([exog, smoother.basis])
    errors = []
    for alpha in res_cv.alphas_grid:
        penalty = block_diag(
            np.zeros((1, 1)),
            *[a * s.cov_der2 for a, s in zip(alpha, smoother.smoothers, strict=True)],
        )
        errors.append([])
        for train, test in KFold(k_folds=4).split(x):
            xtr = x[train]
            params = np.linalg.solve(xtr.T @ xtr + 2 * penalty, xtr.T @ y[train])
            resid = y[test] - x[test] @ params
            errors[-1].append(np.linalg.norm(resid) / len(resid))
    errors = np.array(errors)
    assert_allclose(res_cv.cv_error, errors.mean(1), rtol=1e-8)
    assert_allclose(res_cv.cv_std, errors.std(1), rtol=1e-6)
    assert_allclose(alpha_cv, res_cv.alphas_grid[np.argmin(errors.mean(1))])


def test_train_test_smoothers():
    n = 6
    x = np.zeros(shape=(n, 2))
    x[:, 0] = range(6)
    x[:, 1] = range(6, 12)
    poly = PolynomialSmoother(x, degrees=[3, 3])
    train_index = list(range(3))
    test_index = list(range(3, 6))
    train_smoother, test_smoother = _split_train_test_smoothers(
        poly.x, poly, train_index, test_index
    )

    expected_train_basis = [
        [0.0, 0.0, 0.0, 6.0, 36.0, 216.0],
        [1.0, 1.0, 1.0, 7.0, 49.0, 343.0],
        [2.0, 4.0, 8.0, 8.0, 64.0, 512.0],
    ]
    assert_allclose(train_smoother.basis, expected_train_basis)

    expected_test_basis = [
        [3.0, 9.0, 27.0, 9.0, 81.0, 729.0],
        [4.0, 16.0, 64.0, 10.0, 100.0, 1000.0],
        [5.0, 25.0, 125.0, 11.0, 121.0, 1331.0],
    ]
    assert_allclose(test_smoother.basis, expected_test_basis)
    # the second derivatives are those of the rows of each set
    for train_s, test_s, full_s in zip(
        train_smoother.smoothers,
        test_smoother.smoothers,
        poly.smoothers,
        strict=True,
    ):
        assert_allclose(train_s.der2_basis, full_s.der2_basis[:3], rtol=1e-15)
        assert_allclose(test_s.der2_basis, full_s.der2_basis[3:], rtol=1e-15)


def test_base_penalties_path_cv_deprecated():
    from statsmodels.gam.gam_cross_validation.gam_cross_validation import (
        BasePenaltiesPathCV,
    )

    alphas = [0.1, 1.0, 10.0]
    with pytest.warns(FutureWarning, match="BasePenaltiesPathCV is not used"):
        path_cv = BasePenaltiesPathCV(alphas)
    assert path_cv.alphas is alphas
    assert path_cv.alpha_cv is None
    assert path_cv.cv_error is None
    assert path_cv.cv_std is None


def test_get_sqrt():
    n = 1000
    rs = np.random.RandomState(1)
    x = rs.normal(0, 1, (n, 3))
    x2 = np.dot(x.T, x)

    sqrt_x2 = matrix_sqrt(x2)

    x2_reconstruction = np.dot(sqrt_x2.T, sqrt_x2)
    assert_allclose(x2_reconstruction, x2)


def test_make_augmented_matrix():
    rs = np.random.RandomState(1)
    n = 500
    x = rs.uniform(-1, 1, (n, 3))
    s = np.dot(x.T, x)
    y = np.array(list(range(n)))
    w = rs.uniform(0, 1, n)
    nobs, n_columns = x.shape

    # matrix_sqrt removes redundant rows,
    # if alpha is zero, then no augmentation is needed
    alpha = 0
    aug_y, aug_x, aug_w = make_augmented_matrix(y, x, alpha * s, w)
    expected_aug_x = x
    assert_allclose(aug_x, expected_aug_x)
    expected_aug_y = y
    expected_aug_y[:nobs] = y
    assert_allclose(aug_y, expected_aug_y)
    expected_aug_w = w
    assert_allclose(aug_w, expected_aug_w)

    alpha = 1
    aug_y, aug_x, aug_w = make_augmented_matrix(y, x, s, w)
    rs = matrix_sqrt(alpha * s)
    # alternative version to matrix_sqrt using cholesky is not available
    # rs = sp.linalg.cholesky(alpha * s)
    assert_allclose(np.dot(rs.T, rs), alpha * s)
    expected_aug_x = np.vstack([x, rs])
    assert_allclose(aug_x, expected_aug_x)
    expected_aug_y = np.zeros(shape=(nobs + n_columns,))
    expected_aug_y[:nobs] = y
    assert_allclose(aug_y, expected_aug_y)
    expected_aug_w = np.concatenate((w, [1] * n_columns), axis=0)
    assert_allclose(aug_w, expected_aug_w)


def test_penalized_wls():
    rs = np.random.RandomState(1)
    n = 20
    p = 3
    x = rs.normal(0, 1, (n, 3))
    y = x[:, 1] - x[:, 2] + rs.normal(0, 0.1, n)
    y -= y.mean()

    weights = np.ones(shape=(n,))
    s = rs.normal(0, 1, (p, p))

    pen_wls_res = penalized_wls(y, x, 0 * s, weights)
    ls_res = lm.OLS(y, x).fit()

    assert_allclose(ls_res.params, pen_wls_res.params)


def test_cyclic_cubic_splines():
    cur_dir = Path(__file__).resolve().parent
    file_path = Path(cur_dir).joinpath("results", "cubic_cyclic_splines_from_mgcv.csv")
    data_from_r = pd.read_csv(file_path)

    x = data_from_r[["x0", "x2"]].values
    y = data_from_r["y"].values
    y_est_mgcv = data_from_r[["y_est"]].values  # noqa: F841
    s_mgcv = data_from_r[["s(x0)", "s(x2)"]].values

    dfs = [10, 10]
    ccs = CyclicCubicSplines(x, df=dfs)
    alpha = [0.05 / 2, 0.0005 / 2]
    # TODO: if alpha changes in pirls this should be updated

    gam = GLMGam(y, smoother=ccs, alpha=alpha)
    with warnings.catch_warnings():
        # Warns of singular matrix on OSX only
        warnings.simplefilter("ignore", category=SingularMatrixWarning)
        gam_res = gam.fit(method="pirls")

    s0 = np.dot(ccs.basis[:, ccs.mask[0]], gam_res.params[ccs.mask[0]])
    # TODO: Mean has to be removed
    # removing mean could be replaced by options for intercept handling
    s0 -= s0.mean()

    s1 = np.dot(ccs.basis[:, ccs.mask[1]], gam_res.params[ccs.mask[1]])
    s1 -= s1.mean()  # TODO: Mean has to be removed

    # plt.subplot(2, 1, 1)
    # plt.plot(x[:, 0], s0, '.', label='s0')
    # plt.plot(x[:, 0], s_mgcv[:, 0], '.', label='s0_mgcv')
    # plt.legend(loc='best')
    #
    # plt.subplot(2, 1, 2)
    # plt.plot(x[:, 1], s1, '.', label='s1_est')
    # plt.plot(x[:, 1], s_mgcv[:, 1], '.', label='s1_mgcv')
    # plt.legend(loc='best')
    # plt.show()

    assert_allclose(s0, s_mgcv[:, 0], atol=0.02)
    assert_allclose(s1, s_mgcv[:, 1], atol=0.33)


def test_cubic_splines_no_const():
    # constraints="no-const" drops the constant from the basis of the cubic
    # splines, which are demeaned and rescaled. A GLMGam with a constant
    # gives the fit of the basis with the "center" constraint. Before, it
    # raised a ValueError.
    from statsmodels.gam.smooth_basis import CubicSplines

    def rk(x, z):
        # reproducing kernel of the cubic spline on [0, 1], Wood (2006),
        # Generalized Additive Models, section 3.2.1
        d = np.abs(x - z) - 0.5
        p1 = ((z - 0.5) ** 2 - 1 / 12) * ((x - 0.5) ** 2 - 1 / 12) / 4
        return p1 - (d**4 - d**2 / 2 + 7 / 240) / 24

    rng = np.random.default_rng(20261214)
    nobs = 100
    x = np.sort(rng.uniform(0, 1, nobs))
    y = 1 + np.sin(5 * x) + rng.normal(0, 0.2, nobs)
    smoother = CubicSplines(x[:, None], df=[6], constraints="no-const")
    knots = np.linspace(0, 1, 6 - 2)[:-1]
    unit = (x - x.min()) / (x.max() - x.min())
    raw = np.column_stack([unit, rk(unit[:, None], knots)])
    raw -= raw.mean(0)
    assert_allclose(smoother.basis, raw / np.abs(raw).max(0), rtol=1e-10)
    assert smoother.col_names == [f"x0_s{i}" for i in range(4)]

    exog = np.ones((nobs, 1))
    res = GLMGam(y, exog, smoother=smoother, alpha=[0.1]).fit()
    smoother_center = CubicSplines(x[:, None], df=[6], constraints="center")
    res_center = GLMGam(y, exog, smoother=smoother_center, alpha=[0.1]).fit()
    assert_allclose(res.fittedvalues, res_center.fittedvalues, rtol=1e-10)
    assert_allclose(res.edf.sum(), res_center.edf.sum(), rtol=1e-10)


@pytest.mark.parametrize("constraints", ["center", "no-const"])
@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_cubic_splines_mgcv(family, constraints):
    # results/generate_results_cubic_splines_mgcv.R, mgcv 1.9-4 with the same
    # basis and penalty matrices as paraPen and fixed smoothing parameters
    results_dir = Path(__file__).parent / "results"
    data = pd.read_csv(results_dir / "autos.csv")
    data = data[["city_mpg", "weight", "hp"]].dropna()
    expected = pd.read_csv(results_dir / "results_cubic_splines_mgcv.csv")
    if family == "gaussian":
        fam, sp = Gaussian(), np.array([0.02, 0.5])
        edf = [5.27004200282, 3.04405723202, 1.2259847708]
        scale, deviance = 9.01889936479, 1783.30659258
    else:
        fam, sp = Poisson(), np.array([0.001, 0.02])
        edf = [12.7071450913, 7.38863729314, 4.31850779816]
        scale, deviance = 1, 49.0674268188

    smoother = CubicSplines(
        data[["weight", "hp"]], df=[10, 8], constraints=constraints
    )
    exog = np.ones((len(data), 1))
    # The penalty matrix in the penalized least squares step is sp times S in
    # mgcv and 2 alpha times S in GLMGam.
    mod = GLMGam(
        data["city_mpg"].to_numpy(), exog, smoother=smoother, alpha=sp / 2, family=fam
    )
    res = mod.fit(tol=1e-13, maxiter=200)
    linpred = res.predict(which="linear")
    se = np.sqrt(np.einsum("ij,jk,ik->i", mod.exog, res.cov_params(), mod.exog))
    assert_allclose(linpred, expected[f"{family}_linpred"], rtol=1e-9)
    assert_allclose(se, expected[f"{family}_se"], rtol=1e-8)
    k1 = 1 + smoother.smoothers[0].dim_basis
    edf_res = [res.edf.sum(), res.edf[1:k1].sum(), res.edf[k1:].sum()]
    assert_allclose(edf_res, edf, rtol=1e-8)
    assert_allclose([res.scale, res.deviance], [scale, deviance], rtol=1e-9)


def test_multivariate_cubic_splines():
    rs = np.random.RandomState(0)
    from statsmodels.gam.smooth_basis import CubicSplines

    n = 500
    x1 = np.linspace(-3, 3, n)
    x2 = np.linspace(0, 1, n) ** 2

    x = np.vstack([x1, x2]).T
    y1 = np.sin(x1) / x1
    y2 = x2 * x2
    y0 = y1 + y2
    # need small enough noise variance to get good estimate for this test
    y = y0 + rs.normal(0, 0.3 / 2, n)
    y -= y.mean()
    y0 -= y0.mean()

    alphas = [1e-3, 1e-3]
    cs = CubicSplines(x, df=[10, 10], constraints="center")

    gam = GLMGam(y, exog=np.ones((n, 1)), smoother=cs, alpha=alphas)
    gam_res = gam.fit(method="pirls")

    y_est = gam_res.fittedvalues
    y_est -= y_est.mean()

    # cut the tails
    index = list(range(50, n - 50))
    y_est = y_est[index]
    y0 = y0[index]
    y = y[index]

    # plt.plot(y_est, label='y est')
    # plt.plot(y0, label='y0')
    # plt.plot(y, '.', label='y')
    # plt.legend(loc='best')
    # plt.show()

    assert_allclose(y_est, y0, atol=0.04)


@pytest.mark.parametrize("constraints", [None, "center", "scale"])
def test_cubic_splines_transform(constraints):
    # transform creates the basis for new values of x with the specification
    # of the basis: the same rescaling of x, demeaning and linear transform
    # of the spline values. Before, it kept the spline of the last knot,
    # which the basis drops, and raised.
    def rk(x, z):
        # reproducing kernel of the cubic spline on [0, 1], Wood (2006),
        # Generalized Additive Models, section 3.2.1
        d = np.abs(x - z) - 0.5
        p1 = ((z - 0.5) ** 2 - 1 / 12) * ((x - 0.5) ** 2 - 1 / 12) / 4
        return p1 - (d**4 - d**2 / 2 + 7 / 240) / 24

    rng = np.random.default_rng(20261214)
    x = rng.uniform(2, 6, size=50)
    x_new = np.array([2.5, 3.0, 5.9, 1.5, 6.5])
    smoother = UnivariateCubicSplines(x, df=6, constraints=constraints)

    def splines(values):
        unit = (values - x.min()) / (x.max() - x.min())
        knots = np.linspace(0, 1, 4)[:-1]
        return np.column_stack([np.ones_like(unit), unit, rk(unit[:, None], knots)])

    raw = splines(x)
    raw_new = splines(x_new)
    if constraints is not None:
        # the basis demeans the spline values except for the constant
        mean = raw[:, 1:].mean(0)
        raw[:, 1:] -= mean
        raw_new[:, 1:] -= mean
    # linear transform of the spline values to the basis
    transf = np.linalg.lstsq(raw, smoother.basis, rcond=None)[0]
    assert_allclose(raw @ transf, smoother.basis, rtol=1e-10, atol=1e-12)
    assert_allclose(smoother.transform(x), smoother.basis, rtol=1e-12, atol=1e-14)
    assert_allclose(smoother.transform(x_new), raw_new @ transf, rtol=1e-10)


def test_cubic_splines_predict():
    # predictions of GLMGam with CubicSplines for new values of the smooth
    # terms
    from statsmodels.gam.smooth_basis import CubicSplines

    rng = np.random.default_rng(20261214)
    nobs = 100
    x = np.column_stack([np.linspace(-3, 3, nobs), np.linspace(0, 1, nobs) ** 2])
    y = np.sin(x[:, 0]) + x[:, 1] ** 2 + rng.normal(0, 0.2, nobs)
    smoother = CubicSplines(x, df=[6, 6], constraints="center")
    res = GLMGam(y, exog=np.ones((nobs, 1)), smoother=smoother, alpha=[0.01] * 2).fit()

    predicted = res.predict(exog=np.ones((nobs, 1)), exog_smooth=x)
    assert_allclose(predicted, res.fittedvalues, rtol=1e-12)
    x_new = np.array([[-2.5, 0.1], [0.5, 0.9], [2.9, 0.3]])
    basis_new = smoother.transform(x_new)
    expected = res.params[0] + basis_new @ res.params[1:]
    predicted = res.predict(exog=np.ones((3, 1)), exog_smooth=x_new)
    assert_allclose(predicted, expected, rtol=1e-12)


def test_glm_pirls_compatibility():
    rs = np.random.RandomState(0)

    n = 500
    x1 = np.linspace(-3, 3, n)
    x2 = rs.rand(n)

    x = np.vstack([x1, x2]).T
    y1 = np.sin(x1) / x1
    y2 = x2 * x2
    y0 = y1 + y2
    y = y0 + rs.normal(0, 0.3, n)
    y -= y.mean()
    y0 -= y0.mean()

    # TODO: we have now alphas == alphas_glm
    alphas = [5.75] * 2
    alphas_glm = [1.2] * 2  # noqa: F841
    # using constraints avoids singular exog.
    cs = BSplines(x, df=[10, 10], degree=[3, 3], constraints="center")

    gam_pirls = GLMGam(y, smoother=cs, alpha=alphas)
    gam_glm = GLMGam(y, smoother=cs, alpha=alphas)

    gam_res_glm = gam_glm.fit(method="nm", max_start_irls=0, disp=1, maxiter=20000)
    gam_res_glm = gam_glm.fit(
        start_params=gam_res_glm.params,
        method="bfgs",
        max_start_irls=0,
        disp=1,
        maxiter=20000,
    )
    gam_res_pirls = gam_pirls.fit()

    y_est_glm = np.dot(cs.basis, gam_res_glm.params)
    y_est_glm -= y_est_glm.mean()
    y_est_pirls = np.dot(cs.basis, gam_res_pirls.params)
    y_est_pirls -= y_est_pirls.mean()

    # plt.plot(y_est_pirls)
    # plt.plot(y_est_glm)
    # plt.plot(y, '.')
    # plt.show()
    assert_allclose(gam_res_glm.params, gam_res_pirls.params, atol=5e-5, rtol=5e-5)
    assert_allclose(y_est_glm, y_est_pirls, atol=5e-5)


@pytest.mark.parametrize("kind", ["freq_weights", "var_weights"])
def test_glmgam_pirls_weights(kind):
    # fit with PIRLS uses freq_weights and var_weights as GLM does. Before,
    # they were ignored and fit returned the results without weights.
    rng = np.random.default_rng(20261214)
    nobs = 80
    x = np.sort(rng.uniform(0, 1, nobs))
    y = np.sin(4 * x) + rng.normal(0, 0.3, nobs)
    weights = rng.integers(1, 4, nobs).astype(float)
    smoother = BSplines(x, df=[8], degree=[3], constraints="center")
    exog = np.ones((nobs, 1))
    res = GLMGam(y, exog, smoother=smoother, alpha=[0.5], **{kind: weights}).fit()

    # Gaussian: penalized weighted least squares, penalty 2 * alpha * S
    design = np.column_stack([exog, smoother.basis])
    penalty = block_diag(np.zeros((1, 1)), smoother.smoothers[0].cov_der2)
    xtw = design.T * weights
    params = np.linalg.solve(xtw @ design + 2 * 0.5 * penalty, xtw @ y)
    assert_allclose(res.params, params, rtol=1e-8)
    edf = np.linalg.solve(xtw @ design + 2 * 0.5 * penalty, xtw @ design).diagonal()
    assert_allclose(res.edf, edf, rtol=1e-8)
    # frequency weights count observations, as repeated observations do
    wnobs = weights.sum() if kind == "freq_weights" else nobs
    ssr = weights @ (y - design @ params) ** 2
    assert_allclose(res.scale, ssr / (wnobs - edf.sum()), rtol=1e-8)
    # GCV is the usual wnobs * SSR / (wnobs - edf)**2, for frequency weights
    # that of the repeated observations
    assert_allclose(res.gcv, wnobs * ssr / (wnobs - edf.sum()) ** 2, rtol=1e-8)
    # without penalty, the fit is that of GLM with the same weights
    res0 = GLMGam(y, exog, smoother=smoother, alpha=[0.0], **{kind: weights}).fit()
    res_glm = GLM(y, design, **{kind: weights}).fit()
    assert_allclose(res0.params, res_glm.params, rtol=1e-8)
    assert_allclose(res0.scale, res_glm.scale, rtol=1e-8)
    assert_allclose(res0.bse, res_glm.bse, rtol=1e-8)


def test_zero_penalty():
    x, y, poly = multivariate_sample_data()
    alphas = [0, 0]
    gam_gs = GLMGam(y, smoother=poly, alpha=alphas)
    gam_gs_res = gam_gs.fit()
    y_est_gam = gam_gs_res.predict()

    # Poly basis has linearly related columns, so we need to remove
    # two columns to avoid singular matrix warning
    glm = GLM(y, poly.basis).fit()
    y_est = glm.predict()

    assert_allclose(y_est, y_est_gam)


def test_select_penweight_history_criterion():
    # The history of select_penweight has the criterion of each fit, the
    # value of the objective function of the optimizer. Before, the list of
    # criteria was empty.
    rng = np.random.default_rng(20261214)
    nobs = 100
    x = np.linspace(0, 1, nobs)
    y = np.sin(2 * np.pi * x) + rng.normal(0, 0.3, nobs)
    smoother = BSplines(x, df=[10], degree=[3], constraints="center")
    exog = np.ones((nobs, 1))
    model = GLMGam(y, exog, smoother=smoother, alpha=[1.0])
    model.fit()
    # with start_params, one search runs
    alpha, fit_res, history = model.select_penweight(
        criterion="gcv", start_params=np.array([1.0]), method="nm", disp=False
    )
    nfev = fit_res[3]
    assert len(history["criterion"]) == nfev
    assert len(history["alpha"]) == nfev
    # fmin returns the smallest value of the objective function
    assert_allclose(min(history["criterion"]), fit_res[1], rtol=1e-15)
    for i in [0, nfev // 2, nfev - 1]:
        res = GLMGam(y, exog, smoother=smoother, alpha=history["alpha"][i]).fit()
        assert_allclose(history["criterion"][i], res.gcv, rtol=1e-8)


def _deviance(family, y, mu, weights):
    # the deviance of each family in closed form
    if isinstance(family, Gaussian):
        dev = (y - mu) ** 2
    elif isinstance(family, Poisson):
        dev = 2 * (xlogy(y, y / mu) - (y - mu))
    elif isinstance(family, Binomial):
        dev = -2 * (xlogy(y, mu) + xlogy(1 - y, 1 - mu))
    else:
        dev = 2 * (-np.log(y / mu) + (y - mu) / mu)
    return weights @ dev


@pytest.mark.parametrize("kind", [None, "freq_weights", "var_weights"])
@pytest.mark.parametrize(
    "family",
    [Gaussian(), Poisson(), Binomial(), Gamma(link=Log())],
    ids=["gaussian", "poisson", "binomial", "gamma"],
)
def test_gcv_deviance(family, kind):
    # gcv is n * deviance / (n - edf)**2 for every family, with frequency
    # weights counted in n. Before, it was scale / (1 - edf / n), which is
    # the same for the Gaussian family, where the deviance is the sum of
    # squared residuals, but used the fixed scale 1 for the Poisson and
    # binomial families and the Pearson chi-squared scale for the others.
    rng = np.random.default_rng(20261221)
    nobs = 120
    x = np.sort(rng.uniform(0, 1, nobs))
    signal = np.sin(2 * np.pi * x)
    if isinstance(family, Gaussian):
        y = signal + rng.normal(0, 0.3, nobs)
    elif isinstance(family, Poisson):
        y = rng.poisson(np.exp(1 + signal)).astype(float)
    elif isinstance(family, Binomial):
        y = (rng.uniform(size=nobs) < 1 / (1 + np.exp(-2 * signal))).astype(float)
    else:
        y = rng.gamma(4.0, np.exp(1 + signal) / 4.0)
    weights = rng.integers(1, 4, nobs).astype(float)
    kwds = {} if kind is None else {kind: weights}
    smoother = BSplines(x, df=[8], degree=[3], constraints="center")
    exog = np.ones((nobs, 1))
    res = GLMGam(y, exog, smoother=smoother, alpha=[0.5], family=family, **kwds).fit()
    n = weights.sum() if kind == "freq_weights" else nobs
    dev_weights = weights if kwds else np.ones(nobs)
    deviance = _deviance(family, y, res.fittedvalues, dev_weights)
    edf = res.hat_matrix_trace
    assert_allclose(res.gcv, n * deviance / (n - edf) ** 2, rtol=1e-10)
    if isinstance(family, Gaussian):
        # unchanged, scale / (1 - edf / n) with scale = SSR / (n - edf)
        assert_allclose(res.gcv, res.scale / (1 - edf / n), rtol=1e-14)


def test_select_penweight_gcv_poisson():
    # For a family with the fixed scale 1, gcv was 1 / (1 - edf / n), which
    # does not depend on the residuals and is smallest for the most
    # smoothing, so that criterion="gcv" selected the largest alpha, at the
    # limit exp(20) times the scale alpha, and a linear fit. The gcv of the
    # deviance selects about the smoothing that the aic selects.
    rng = np.random.default_rng(20261221)
    nobs = 200
    x = np.sort(rng.uniform(0, 1, nobs))
    y = rng.poisson(np.exp(1 + np.sin(2 * np.pi * x))).astype(float)
    smoother = BSplines(x, df=[10], degree=[3], constraints="center")
    exog = np.ones((nobs, 1))
    model = GLMGam(y, exog, smoother=smoother, alpha=[1.0], family=Poisson())
    # the limit of alpha, W is mu at the starting mu of the iterations
    mu = (y + y.mean()) / 2
    s_diag = np.diag(smoother.smoothers[0].cov_der2)
    xwx_diag = np.sum(mu[:, None] * smoother.basis**2, axis=0)
    alpha_max = xwx_diag.mean() / s_diag.mean() * np.exp(20)

    results = {}
    for criterion in ["gcv", "aic"]:
        alpha = model.select_penweight(criterion, method="nm", disp=False)[0]
        assert alpha[0] < 1e-6 * alpha_max
        results[criterion] = GLMGam(
            y, exog, smoother=smoother, alpha=alpha, family=Poisson()
        ).fit()
    # about the same effective degrees of freedom, more than the 2 of a line
    edf_gcv = results["gcv"].hat_matrix_trace
    assert edf_gcv > 4
    assert_allclose(edf_gcv, results["aic"].hat_matrix_trace, rtol=0.1)
    # The aic is the unbiased risk criterion, deviance + 2 * edf, up to a
    # constant that does not depend on alpha
    constant = -2 * np.sum(xlogy(y, y) - y - gammaln(y + 1))
    for res in results.values():
        assert_allclose(
            res.aic, res.deviance + 2 * res.hat_matrix_trace + constant, rtol=1e-12
        )


def test_spl_s():
    # matrix from R
    spl_s_R = [
        [0, 0, 0.000000000, 0.000000000, 0.000000000, 0.000000000],
        [0, 0, 0.000000000, 0.000000000, 0.000000000, 0.000000000],
        [0, 0, 0.001400000, 0.000200000, -0.001133333, -0.001000000],
        [0, 0, 0.000200000, 0.002733333, 0.001666667, -0.001133333],
        [0, 0, -0.001133333, 0.001666667, 0.002733333, 0.000200000],
        [0, 0, -0.001000000, -0.001133333, 0.000200000, 0.001400000],
    ]

    rs = np.random.RandomState(1)
    x = rs.normal(0, 1, 10)
    xk = np.array([0.2, 0.4, 0.6, 0.8])
    cs = UnivariateCubicSplines(x, df=4)
    cs.knots = xk

    spl_s = cs._splines_s()
    assert_allclose(spl_s_R, spl_s, atol=4.0e-10)


def test_partial_values2():
    rs = np.random.RandomState(0)
    n = 1000
    x = rs.uniform(0, 1, (n, 2))
    x = x - x.mean()
    y = x[:, 0] * x[:, 0] + rs.normal(0, 0.01, n)
    y -= y.mean()
    alpha = 0.0
    # BUG: mask is incorrect if exog is not None, start_idx missing
    # bsplines = BSplines(x, degree=[3] * 2, df=[10] * 2)
    # glm_gam = GLMGam(y, exog=np.ones((len(y), 1)), smoother=bsplines,
    #                  alpha=alpha)
    bsplines = BSplines(x, degree=[3] * 2, df=[10] * 2, include_intercept=[True, False])
    glm_gam = GLMGam(y, smoother=bsplines, alpha=alpha)
    res_glm_gam = glm_gam.fit(method="pirls", max_start_irls=0, disp=0, maxiter=5000)
    glm = GLM(y, bsplines.basis)  # noqa: F841

    # case with constant column in exog is currently wrong
    # ex = np.column_stack((np.zeros((len(y), 1)), bsplines.smoothers[0].basis,
    #                       np.zeros_like(bsplines.smoothers[1].basis) ))
    ex = np.column_stack(
        (bsplines.smoothers[0].basis, np.zeros_like(bsplines.smoothers[1].basis))
    )

    y_est = res_glm_gam.predict(ex, transform=False)
    y_partial_est, se = res_glm_gam.partial_values(0)

    assert_allclose(y_est, y_partial_est, atol=0.05)
    assert se.min() < 100
    # TODO: sometimes the SE reported by partial_values is very large.
    # This should be double checked


def test_partial_values():
    # this test is only approximate because we do not use the same spline
    # basis functions (knots) as mgcv
    cur_dir = Path(__file__).resolve().parent
    file_path = Path(cur_dir).joinpath("results", "prediction_from_mgcv.csv")

    data_from_r = pd.read_csv(file_path)

    # dataset used to train the R model
    x = data_from_r.x.values
    y = data_from_r.y.values
    se_from_mgcv = data_from_r.y_est_se
    df = [10]
    degree = [6]
    bsplines = BSplines(x, degree=degree, df=df, include_intercept=True)

    # TODO: alpha found by trial and error to pass assert
    alpha = 0.025 / 115 * 500
    glm_gam = GLMGam(y, smoother=bsplines, alpha=alpha)
    res_glm_gam = glm_gam.fit(maxiter=10000, method="bfgs")
    # TODO: if IRLS is used res_glm_gam has not partial_values.

    univ_bsplines = bsplines.smoothers[0]  # noqa: F841
    hat_y, se = res_glm_gam.partial_values(0)

    assert_allclose(hat_y, data_from_r["y_est"], rtol=0, atol=0.008)
    # TODO: bug missing scale
    bug_fact = np.sqrt(res_glm_gam.scale) * 0.976  # this is = 0.106
    assert_allclose(se, se_from_mgcv * bug_fact, rtol=0, atol=0.008)


def _fit_gam_linear_and_smooth():
    # Gaussian GAM with a constant, a linear term and two smooth terms
    rng = np.random.default_rng(20261214)
    nobs = 100
    x = np.column_stack([np.linspace(-1, 1, nobs), rng.uniform(0, 2, nobs)])
    z = rng.standard_normal(nobs)
    y = np.sin(3 * x[:, 0]) + x[:, 1] ** 2 + 0.5 * z + rng.normal(0, 0.3, nobs)
    smoother = BSplines(x, df=[8, 6], degree=[3, 3], constraints="center")
    exog = np.column_stack([np.ones(nobs), z])
    model = GLMGam(y, exog, smoother=smoother, alpha=[1.0, 2.0])
    return model.fit(), x, y


@pytest.mark.parametrize("include_constant", [True, False])
@pytest.mark.parametrize("smooth_index", [0, 1])
def test_partial_values_include_constant(include_constant, smooth_index):
    # The partial values are the linear prediction, and its standard error,
    # of a design that is zero except for the columns of the smooth term and,
    # if include_constant is True, the constant
    res, _, _ = _fit_gam_linear_and_smooth()
    model = res.model
    assert model.data.const_idx == 0
    mask = model.smoother.mask[smooth_index]
    exog = np.zeros_like(model.exog)
    exog[:, 2:][:, mask] = model.smoother.basis[:, mask]
    if include_constant:
        exog[:, 0] = 1
    pred = res.get_prediction(exog, transform=False)

    linpred, se = res.partial_values(smooth_index, include_constant=include_constant)
    assert_allclose(linpred, pred.predicted, rtol=1e-12)
    assert_allclose(se, pred.se, rtol=1e-10)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_partial_plot(close_figures):
    # verify that plot and partial_values method agree
    # the model only has one component so partial values is the same as
    # fittedvalues
    # Generate a plot to visualize analyze the result.

    cur_dir = Path(__file__).resolve().parent
    file_path = Path(cur_dir).joinpath("results", "prediction_from_mgcv.csv")

    data_from_r = pd.read_csv(file_path)

    # dataset used to train the R model
    x = data_from_r.x.values
    y = data_from_r.y.values
    se_from_mgcv = data_from_r.y_est_se  # noqa: F841
    df = [10]
    degree = [6]
    bsplines = BSplines(x, degree=degree, df=df)

    alpha = 0.03
    glm_gam = GLMGam(y, smoother=bsplines, alpha=alpha)
    res_glm_gam = glm_gam.fit(maxiter=10000, method="bfgs")

    fig = res_glm_gam.plot_partial(0)
    xp, yp = fig.axes[0].get_children()[0].get_data()
    # Note xp and yp are sorted by x
    sort_idx = np.argsort(x)
    hat_y, se = res_glm_gam.partial_values(0)
    # assert that main plot line is the prediction
    assert_allclose(xp, x[sort_idx])
    assert_allclose(yp, hat_y[sort_idx])

    # Uncomment to visualize the plot
    # import matplotlib.pyplot as plt
    # res_glm_gam.plot_partial(0)
    # plt.plot(x, y, '.')
    # plt.show()


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("plot_se", [True, False])
def test_partial_plot_cpr(close_figures, plot_se):
    # The component plus residual points are the partial values plus the
    # residuals, y - fitted for the Gaussian family, sorted by x. The band is
    # the partial values plus and minus 1.96 standard errors.
    import matplotlib.pyplot as plt

    res, x, y = _fit_gam_linear_and_smooth()
    fig, ax = plt.subplots()
    fig_out = res.plot_partial(1, plot_se=plot_se, cpr=True, ax=ax)
    assert fig_out is fig

    order = np.argsort(x[:, 1])
    linpred, se = res.partial_values(1)
    resid = y - res.fittedvalues
    points = ax.collections[0].get_offsets()
    assert_allclose(points[:, 0], x[order, 1], rtol=1e-15)
    assert_allclose(points[:, 1], (linpred + resid)[order], rtol=1e-12)
    lines = [line.get_xydata() for line in ax.lines]
    expected = [linpred[order]]
    if plot_se:
        expected += [(linpred + 1.96 * se)[order], (linpred - 1.96 * se)[order]]
    assert len(lines) == len(expected)
    for line, values in zip(lines, expected, strict=True):
        assert_allclose(line[:, 0], x[order, 1], rtol=1e-15)
        assert_allclose(line[:, 1], values, rtol=1e-12)
    assert ax.get_xlabel() == "x1"


def test_cov_params():

    rs = np.random.RandomState(0)
    n = 1000
    x = rs.uniform(0, 1, (n, 2))
    x = x - x.mean()
    y = x[:, 0] * x[:, 0] + rs.normal(0, 0.01, n)
    y -= y.mean()

    bsplines = BSplines(x, degree=[3] * 2, df=[10] * 2, constraints="center")
    alpha = [0, 0]
    glm_gam = GLMGam(y, smoother=bsplines, alpha=alpha)
    res_glm_gam = glm_gam.fit(method="pirls", max_start_irls=0, disp=0, maxiter=5000)
    glm = GLM(y, bsplines.basis)
    res_glm = glm.fit()

    assert_allclose(res_glm.cov_params(), res_glm_gam.cov_params(), rtol=0.0025)

    alpha = 1e-13
    glm_gam = GLMGam(y, smoother=bsplines, alpha=alpha)
    res_glm_gam = glm_gam.fit(method="pirls", max_start_irls=0, disp=0, maxiter=5000)

    assert_allclose(res_glm.cov_params(), res_glm_gam.cov_params(), atol=1e-10)

    res_glm_gam = glm_gam.fit(method="bfgs", max_start_irls=0, disp=0, maxiter=5000)

    assert_allclose(
        res_glm.cov_params(), res_glm_gam.cov_params(), rtol=1e-4, atol=1e-8
    )


def test_glmgam_results_hat_matrix_cv_gcv_test_significance():
    from statsmodels.gam.smooth_basis import CubicSplines

    rs = np.random.RandomState(0)
    n = 200
    x1 = np.linspace(-3, 3, n)
    x2 = np.linspace(0, 1, n) ** 2
    x = np.vstack([x1, x2]).T
    y = np.sin(x1) / x1 + x2 * x2 + rs.normal(0, 0.2, n)

    cs = CubicSplines(x, df=[6, 6], constraints="center")
    gam = GLMGam(y, exog=np.ones((n, 1)), smoother=cs, alpha=[1e-2, 1e-2])
    res = gam.fit(method="pirls")

    # hat_matrix_trace/diag and gcv/cv are simple closed forms over
    # get_hat_matrix_diag() -- recompute independently
    hd = res.get_hat_matrix_diag(observed=True)
    assert_allclose(res.hat_matrix_diag, hd)
    assert_allclose(res.hat_matrix_trace, hd.sum())
    # the usual GCV, n * SSR / (n - edf)**2. Before, it was n / (n - edf)
    # times larger.
    ssr = np.sum((y - res.fittedvalues) ** 2)
    assert_allclose(res.gcv, n * ssr / (n - hd.sum()) ** 2, rtol=1e-12)
    expected_cv = ((res.resid_pearson / (1.0 - hd)) ** 2).sum() / res.nobs
    assert_allclose(res.cv, expected_cv)

    # test_significance(i) is a wald_test restricted to smooth term i's
    # columns, using that term's effective degrees of freedom
    for i in range(2):
        wt = res.test_significance(i)
        assert 0 <= wt.pvalue <= 1
        mask = cs.mask[i]
        start = gam.k_exog_linear
        idx = start + np.nonzero(mask)[0][0]
        k_constraints = mask.sum()
        assert_allclose(wt.df_denom, res.edf[idx:idx + k_constraints].sum())


def test_glmgam_cv_freq_weights_mgcv():
    # cv of frequency weights is that of the repeated observations, it was
    # 7.800 instead of 6.052.
    # R 4.6.2, mgcv 1.9.4:
    #   sm <- 's(weight, bs = "bs", k = 12) + s(hp, bs = "bs", k = 10)'
    #   m <- gam(as.formula(paste("city_mpg ~ fuel + drive +", sm)),
    #            data = d[rep(seq_len(nrow(d)), rep_len(1:3, nrow(d))), ],
    #            knots = kn, sp = 2 * c(1e5, 1e4),
    #            control = gam.control(scalePenalty = FALSE, epsilon = 1e-13))
    #   mean((residuals(m, "pearson") / (1 - m$hat))^2)
    # with d the complete rows of autos.csv and kn the knots of BSplines.
    path = Path(__file__).parent / "results" / "autos.csv"
    data = pd.read_csv(path)[["city_mpg", "fuel", "drive", "weight", "hp"]].dropna()
    exog = np.column_stack(
        [
            np.ones(len(data)),
            data["fuel"] == "gas",
            data["drive"] == "fwd",
            data["drive"] == "rwd",
        ]
    ).astype(float)
    smoother = BSplines(
        data[["weight", "hp"]].to_numpy(dtype=float),
        df=[12, 10],
        degree=[3, 3],
        constraints="center",
        include_intercept=True,
    )
    endog = data["city_mpg"].to_numpy(dtype=float)
    freq_weights = np.resize([1.0, 2.0, 3.0], len(data))
    model = GLMGam(
        endog, exog, smoother=smoother, alpha=[1e5, 1e4], freq_weights=freq_weights
    )
    res = model.fit(tol=1e-13)
    assert_allclose(res.cv, 6.05238763250002, rtol=1e-8)


@pytest.mark.parametrize(
    "family, alpha",
    [
        ("gaussian_log", 1.0),
        ("gaussian_log", 1e6),
        ("gaussian", 10.0),
        ("gamma_log", 10.0),
    ],
)
def test_glmgam_hat_matrix_penalized(family, alpha):
    # The hat matrix of GLMGam after PIRLS is w x' (X' W X + 2 S)^-1 x, with
    # the weights W of the fit (penalized_wls uses twice the penalty matrix S)
    # and the weights w of the expected information at the final params. Its
    # edf are the diagonal of (X' W X + 2 S)^-1 X' w X.
    # - Gaussian, log link: w = mu**2. The weights of the observed
    #   information, mu * (2 * mu - endog), are negative for some
    #   observations of the ccard data. With alpha=1e6 the penalty lowers
    #   edf.sum() from 6 to about 5.5, with alpha=1 it has almost no effect.
    #   W = mu**2 is model.weights of the last PIRLS
    #   iteration, which uses the mu of the iteration before. Where PIRLS
    #   stops depends on the BLAS: this W differs from mu**2 at the final
    #   params by 4e-12 to 2e-8 on one machine, and edf computed with the
    #   latter differed by 2.5e-8 on Linux.
    # - Gaussian, identity link: w = W = 1.
    # - Gamma, log link: w = W = 1, the observed information has endog / mu.
    from statsmodels.datasets import ccard
    from statsmodels.genmod.families import Gamma, links
    from statsmodels.tools.sm_exceptions import SpecificationWarning

    data = ccard.load_pandas().data
    endog = data["AVGEXP"].to_numpy(dtype=float)
    smoother = BSplines(data[["AGE"]].to_numpy(dtype=float), df=[4], degree=[3])
    exog = np.column_stack(
        [np.ones(len(endog)), data[["INCOME", "OWNRENT"]].to_numpy(dtype=float)]
    )
    fam = {
        "gaussian_log": Gaussian(links.Log()),
        "gaussian": Gaussian(),
        "gamma_log": Gamma(links.Log()),
    }[family]
    model = GLMGam(endog, exog, smoother=smoother, alpha=[alpha], family=fam)
    with warnings.catch_warnings():
        # also for the Gaussian family with log link, PIRLS does not use the
        # observed information
        warnings.simplefilter("error", SpecificationWarning)
        res = model.fit(tol=1e-12)
        weights_pirls = model.weights.copy()
        edf = res.edf
        hat_matrix_diag = res.hat_matrix_diag
        hat_influence = res.get_influence().hat_matrix_diag
        # a later fit of the same model changes its df_resid and so the
        # scale that it estimates, which the hat matrix of res must not use
        model.fit(maxiter=1)
        hat_refit = res.get_hat_matrix_diag()

    mu = res.fittedvalues
    x = np.column_stack([exog, smoother.basis])
    if family == "gaussian_log":
        weights = mu**2
        weights_fit = weights_pirls
    else:
        weights_fit = weights = np.ones(len(endog))
    penalty = block_diag(np.zeros((3, 3)), alpha * smoother.smoothers[0].cov_der2)
    cov = np.linalg.inv((x.T * weights_fit) @ x + 2 * penalty)
    hat = weights * np.einsum("ij,jk,ik->i", x, cov, x)
    edf_expected = np.diag(cov @ (x.T * weights) @ x)
    # both sides use the same params and weights, so they differ by rounding
    # only: cond(X' W X + 2 S) is at most 1.5e5, cond * eps is 3e-11
    assert_allclose(hat_matrix_diag, hat, rtol=1e-8)
    # get_influence uses the penalized hat matrix of GLMGam, not that of GLM
    assert_allclose(hat_influence, hat, rtol=1e-8)
    assert_allclose(hat_refit, hat, rtol=1e-8)
    assert_allclose(edf, edf_expected, rtol=1e-8)
    assert_allclose(res.df_model, edf_expected.sum() - 1, rtol=1e-8)
    resid_pearson = endog - mu if family != "gamma_log" else (endog - mu) / mu
    scale = np.sum(resid_pearson**2) / (len(endog) - edf_expected.sum())
    assert_allclose(res.scale, scale, rtol=1e-8)


@pytest.mark.parametrize(
    "family, alpha, edf, scale, linpred_se",
    [
        (
            Gamma(Log()),
            [1e9, 1e7],
            [7.030451747021364, 1.9463134970835148, 1.0841382499378496],
            0.00858131596439402,
            [
                0.0144488869197415,
                0.0144488869197415,
                0.0143557637069225,
                0.0101845107889396,
                0.0314603342904584,
            ],
        ),
        (
            InverseGaussian(Log()),
            [1e8, 1e6],
            [6.6433965619100706, 1.594837828508888, 1.048558733401184],
            0.000382151757282912,
            [
                0.0139476610409686,
                0.0139476610409686,
                0.0130849348015072,
                0.0102148060104132,
                0.0313864864412726,
            ],
        ),
    ],
    ids=["gamma", "inverse_gaussian"],
)
def test_glmgam_noncanonical_edf_mgcv(family, alpha, edf, scale, linpred_se):
    # Fixed penalty weights. The hat matrix combined the observed hessian with
    # the covariance from the expected one, edf.sum() of the Gamma model was
    # 7.105 instead of 7.030.
    # R 4.6.2, mgcv 1.9.4:
    #   sm <- 's(weight, bs = "bs", k = 12) + s(hp, bs = "bs", k = 10)'
    #   gam(as.formula(paste("city_mpg ~ fuel + drive +", sm)),
    #       family = Gamma("log"), data = d, knots = kn,
    #       sp = 2 * c(1e9, 1e7), control = gam.control(
    #           scalePenalty = FALSE, scale.est = "pearson", epsilon = 1e-13))
    # and inverse.gaussian("log") with sp = 2 * c(1e8, 1e6), where d are the
    # complete rows of autos.csv and kn the knots of BSplines.
    path = Path(__file__).parent / "results" / "autos.csv"
    data = pd.read_csv(path)[["city_mpg", "fuel", "drive", "weight", "hp"]].dropna()
    exog = np.column_stack(
        [
            np.ones(len(data)),
            data["fuel"] == "gas",
            data["drive"] == "fwd",
            data["drive"] == "rwd",
        ]
    ).astype(float)
    smoother = BSplines(
        data[["weight", "hp"]].to_numpy(dtype=float),
        df=[12, 10],
        degree=[3, 3],
        constraints="center",
        include_intercept=True,
    )
    endog = data["city_mpg"].to_numpy(dtype=float)
    model = GLMGam(endog, exog, smoother=smoother, alpha=alpha, family=family)
    res = model.fit(tol=1e-13)

    edf_res = [res.edf.sum(), res.edf[4:15].sum(), res.edf[15:].sum()]
    assert_allclose(edf_res, edf, rtol=1e-8)
    assert_allclose(res.scale, scale, rtol=1e-8)
    pred = res.get_prediction(which="linear")
    assert_allclose(pred.se[:5], linpred_se, rtol=1e-8)
    for hat in [
        res.get_hat_matrix_diag(),
        res.get_hat_matrix_diag(observed=False),
        res.get_influence().hat_matrix_diag,
    ]:
        assert_allclose(hat, res.hat_matrix_diag, rtol=1e-12)


@pytest.mark.parametrize("method", ["pirls", "newton"])
def test_glmgam_noncanonical_hat_matrix_method(method):
    # The hat matrix uses the hessian of the covariance of the parameters,
    # the expected one for PIRLS and the observed one for the optimizers
    rng = np.random.default_rng(20261231)
    nobs = 80
    x = np.sort(rng.uniform(-2, 2, nobs))
    y = rng.gamma(2, np.exp(np.sin(x)) / 2)
    smoother = BSplines(x, df=[6], degree=[3], include_intercept=True)
    model = GLMGam(y, smoother=smoother, alpha=0.5, family=Gamma(Log()))
    res = model.fit(method=method, tol=1e-12)

    # Gamma with log link: the weights of the expected information are 1,
    # those of the observed information are endog / mu
    weights = np.ones(nobs) if method == "pirls" else y / res.fittedvalues
    basis = smoother.basis
    penalty = 2 * 0.5 * smoother.smoothers[0].cov_der2
    cov = np.linalg.inv((basis.T * weights) @ basis + penalty)
    hat = weights * np.einsum("ij,jk,ik->i", basis, cov, basis)
    # rtol: newton stops at its own tolerance
    assert_allclose(res.hat_matrix_diag, hat, rtol=1e-6)
    assert_allclose(res.edf.sum(), hat.sum(), rtol=1e-6)

    # without penalization edf is the number of parameters
    model = GLMGam(y, smoother=smoother, alpha=0, family=Gamma(Log()))
    res = model.fit(method=method, tol=1e-12)
    assert_allclose(res.edf.sum(), basis.shape[1], rtol=1e-8)


def test_glmgam_influence_penalized():
    # The changes in the parameters use the information matrix with the
    # penalty. Without the division by 1 - hii they are the derivative of the
    # estimates with respect to the weight of an observation.
    rng = np.random.default_rng(20261230)
    n = 60
    x = np.sort(rng.uniform(-2, 2, n))
    y = rng.poisson(np.exp(0.5 + np.sin(x)))
    smoother = BSplines(x[:, None], df=[6], degree=[3])

    def fit(weights):
        model = GLMGam(
            y,
            np.ones((n, 1)),
            smoother=smoother,
            alpha=[5.0],
            family=Poisson(),
            freq_weights=weights,
        )
        return model.fit(tol=1e-13, maxiter=200)

    res = fit(np.ones(n))
    infl = res.get_influence()
    for i in [0, 20, 40, 59]:
        change = 1e-4 * (np.arange(n) == i)
        deriv = (fit(1 + change).params - fit(1 - change).params) / 2e-4
        d_params = infl.d_params[i] * (1 - infl.hat_matrix_diag[i])
        # atol: numerical error of the derivative, relative to the size of the
        # standard errors
        assert_allclose(d_params / res.bse, deriv / res.bse, rtol=1e-6, atol=1e-6)


def test_glmgam_binomial_counts_mgcv():
    # 60 trials for each observation and fixed penalty weights. PIRLS ignored
    # the number of trials, edf.sum() was 453 instead of 13.3.
    # R 4.6.2, mgcv 1.9.4:
    #   sm <- 's(weight, bs = "bs", k = 12) + s(hp, bs = "bs", k = 10)'
    #   gam(as.formula(paste("cbind(city_mpg, 60 - city_mpg) ~ fuel + drive +",
    #                        sm)),
    #       family = binomial(), data = d, knots = kn, sp = 2 * c(1e8, 1e6),
    #       control = gam.control(scalePenalty = FALSE, epsilon = 1e-13))
    # with d the complete rows of autos.csv and kn the knots of BSplines.
    path = Path(__file__).parent / "results" / "autos.csv"
    data = pd.read_csv(path)[["city_mpg", "fuel", "drive", "weight", "hp"]].dropna()
    city_mpg = data["city_mpg"].to_numpy(dtype=float)
    exog = np.column_stack(
        [
            np.ones(len(data)),
            data["fuel"] == "gas",
            data["drive"] == "fwd",
            data["drive"] == "rwd",
        ]
    ).astype(float)
    smoother = BSplines(
        data[["weight", "hp"]].to_numpy(dtype=float),
        df=[12, 10],
        degree=[3, 3],
        constraints="center",
        include_intercept=True,
    )
    endog = np.column_stack([city_mpg, 60 - city_mpg])
    model = GLMGam(endog, exog, smoother=smoother, alpha=[1e8, 1e6], family=Binomial())
    res = model.fit(tol=1e-13)

    edf = [res.edf.sum(), res.edf[4:15].sum(), res.edf[15:].sum()]
    assert_allclose(
        edf, [13.267662077186339, 6.315992041671452, 2.9516700355148866], rtol=1e-8
    )
    assert_allclose(res.deviance, 65.8220675187215, rtol=1e-10)
    pred = res.get_prediction(which="linear")
    linpred = [
        -0.559885252995881,
        -0.559885252995881,
        -0.779482704457988,
        -0.399323098463988,
        -0.68664926333702,
    ]
    linpred_se = [
        0.0588239728205499,
        0.0588239728205499,
        0.0600864761517501,
        0.0455501312976605,
        0.103163804872124,
    ]
    assert_allclose(pred.predicted[:5], linpred, rtol=1e-8)
    assert_allclose(pred.se[:5], linpred_se, rtol=1e-8)


def test_glmgam_binomial_counts_unequal_trials():
    # Counts are the same model as the proportions with the number of trials
    # as var_weights
    rng = np.random.default_rng(20261231)
    nobs = 80
    x = np.sort(rng.uniform(-2, 2, nobs))
    trials = rng.integers(1, 80, nobs)
    successes = rng.binomial(trials, 1 / (1 + np.exp(-np.sin(2 * x))))
    smoother = BSplines(x, df=[8], degree=[3], constraints="center")
    exog = np.ones((nobs, 1))
    counts = GLMGam(
        np.column_stack([successes, trials - successes]),
        exog,
        smoother=smoother,
        alpha=1.0,
        family=Binomial(),
    )
    weighted = GLMGam(
        successes / trials,
        exog,
        smoother=smoother,
        alpha=1.0,
        family=Binomial(),
        var_weights=trials,
    )
    res = counts.fit(tol=1e-13)
    res_weighted = weighted.fit(tol=1e-13)
    for name in ["params", "bse", "edf", "deviance", "pearson_chi2"]:
        expected = getattr(res_weighted, name)
        assert_allclose(getattr(res, name), expected, rtol=1e-10, err_msg=name)

    kwds = {"criterion": "gcv", "method": "nm", "disp": 0}
    alpha, _, history = counts.select_penweight(**kwds)
    alpha_weighted, _, history_weighted = weighted.select_penweight(**kwds)
    # the search starts from a value computed from the weights of the data
    assert_allclose(history["alpha"][:5], history_weighted["alpha"][:5], rtol=1e-10)
    # the criterion is flat at the minimum
    assert_allclose(alpha, alpha_weighted, rtol=1e-4)


def test_pirls_convergence_at_iteration_limit():
    # GH-12136: only the last update meets the deviance tolerance.
    from statsmodels.genmod.families import Poisson

    x = np.linspace(0, 1, 100)
    y = np.random.default_rng(42).poisson(np.exp(1 + x))
    smoother = BSplines(x, df=[6], degree=[3])
    model = GLMGam(
        y, np.ones((len(x), 1)), smoother=smoother, alpha=0.1, family=Poisson()
    )
    tol = 1e-8
    res = model.fit(maxiter=5, tol=tol)
    changes = np.abs(np.diff(res.fit_history["deviance"]))
    assert changes[-1] < tol < changes[-2]
    assert res.converged


@pytest.mark.parametrize("method", ["pirls", "bfgs"])
@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_glmgam_perfect_prediction_warns(method, alpha):
    # An exact fit, where the fitted mean equals endog, gives a
    # PerfectSeparationWarning and the results, as in GLM. Before, PIRLS,
    # which also gives the start values of "bfgs", raised
    # PerfectSeparationError.
    rng = np.random.default_rng(20261218)
    nobs = 60
    x = np.sort(rng.uniform(0, 1, nobs))
    z = rng.standard_normal(nobs)
    exog = np.column_stack([np.ones(nobs), z])
    smoother = BSplines(x, df=[6], degree=[3], constraints="center")
    # a linear function has a zero second derivative, so the penalty is zero
    # and the smooth term fits it exactly for every alpha
    smooth = 3 * (x - x.mean())
    endog = 1 + 2 * z + smooth
    model = GLMGam(endog, exog, smoother=smoother, alpha=alpha)
    with pytest.warns(PerfectSeparationWarning, match="Perfect separation") as record:
        res = model.fit(method=method)
    # the warnings point to the call of fit
    assert {w.filename for w in record} == {__file__}
    assert_allclose(res.params[:2], [1.0, 2.0], rtol=1e-10)
    assert_allclose(res.fittedvalues, endog, rtol=1e-10)
    # atol: the smooth term is zero at the mean of x, and its values are of
    # order 1
    assert_allclose(smoother.basis @ res.params[2:], smooth, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("method", ["pirls", "bfgs"])
def test_glmgam_observed_hat_warns_once_per_fit(method):
    # The weights of the observed information of the Gaussian log model,
    # mu * (2 * mu - endog), are negative if endog > 2 * mu. With "bfgs" the
    # fit warns once, although it computes edf for its results and for the
    # PIRLS start values, and the attributes based on edf and the hat matrix
    # do not warn again. PIRLS does not use the observed information and does
    # not warn.
    from statsmodels.datasets import ccard
    from statsmodels.genmod.families import links
    from statsmodels.tools.sm_exceptions import SpecificationWarning

    data = ccard.load_pandas().data
    endog = data["AVGEXP"].to_numpy(dtype=float)
    smoother = BSplines(data[["AGE"]].to_numpy(dtype=float), df=[4], degree=[3])
    exog = np.column_stack(
        [np.ones(len(endog)), data[["INCOME", "OWNRENT"]].to_numpy(dtype=float)]
    )
    model = GLMGam(
        endog, exog, smoother=smoother, alpha=[1.0], family=Gaussian(links.Log())
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        res = model.fit(method=method)
        for attr in ["edf", "hat_matrix_diag", "gcv", "cv"]:
            getattr(res, attr)
        res.summary()
    # where "bfgs" stops depends on the platform, so the sign of the weights
    # is checked at its params, and its own warnings are not tested here
    # 8 observations of the ccard data have endog > 2 * mu at the PIRLS
    # estimate, up to endog / mu = 80
    n_warn = int(method == "bfgs" and np.any(endog > 2 * res.fittedvalues))
    msg = (
        "Some weights of the observed information are negative, which the "
        "link function gives for observations far from the mean. The expected "
        "information is used instead for the hat matrix and the effective "
        "degrees of freedom, edf, and so for df_model, df_resid and the scale "
        "estimate."
    )
    record = [w for w in record if issubclass(w.category, SpecificationWarning)]
    expected = [(msg, __file__)] * n_warn
    assert [(str(w.message), w.filename) for w in record] == expected
    assert np.all(np.isfinite(res.edf))
    assert np.isfinite(res.scale)


def _fit_gam_with_formula_exog():
    mgr = FormulaManager()
    rng = np.random.default_rng(4212)
    nobs = 40
    week = np.linspace(1.0, 17.0, nobs)
    plot_treat = np.where(np.arange(nobs) % 2, "Drought", "Ambient")
    endog = np.sin(week / 3) + (plot_treat == "Drought") + rng.normal(0, 0.05, nobs)
    data = pd.DataFrame({"Week": week, "Plot_treat": plot_treat, "y": endog})

    smoother = BSplines(
        data["Week"].values,
        df=5,
        degree=3,
        variable_names=["Week"],
        constraints="center",
        include_intercept=True,
    )
    exog = mgr.get_matrices("Plot_treat", data=data, pandas=True)
    res = GLMGam(data["y"], exog=exog, smoother=smoother).fit(
        method="newton", use_t=True
    )
    return mgr, data, res, exog


@pytest.mark.parametrize("exog_smooth_kind", ["array", "series", "frame"])
def test_predict_with_design_matrix_exog(exog_smooth_kind):
    mgr, data, res, exog = _fit_gam_with_formula_exog()
    new = pd.DataFrame({"Week": np.linspace(1.5, 16.5, 10)})
    new["Plot_treat"] = "Ambient"
    exog_new = mgr.get_matrices(mgr.get_model_spec(exog), new, pandas=True)
    exog_smooth = {
        "array": new["Week"].values,
        "series": new["Week"],
        "frame": new[["Week"]],
    }[exog_smooth_kind]

    expected = res.predict(exog=new, exog_smooth=new["Week"].values)

    pred = res.get_prediction(exog=exog_new, exog_smooth=exog_smooth)
    assert pred.predicted.shape == (len(new),)
    assert np.isfinite(pred.predicted).all()
    assert_allclose(pred.predicted, expected, rtol=1e-12)

    predicted = res.predict(exog=exog_new, exog_smooth=exog_smooth)
    assert predicted.shape == (len(new),)
    assert_allclose(predicted, expected, rtol=1e-12)

    # A design matrix without attached metadata is recognized by its column
    # names and is not transformed a second time.
    exog_plain = pd.DataFrame(
        np.asarray(exog_new), columns=list(exog_new.columns), index=new.index
    )
    predicted = res.predict(exog=exog_plain, exog_smooth=exog_smooth)
    assert_allclose(predicted, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["row", "nan"])
def test_predict_formula_exog_data(kind):
    # The data of the linear terms of a formula model can be a row as a
    # Series or a DataFrame with missing values. In-sample predictions are
    # the fitted values, rows with missing values are nan.
    rng = np.random.default_rng(20261214)
    nobs = 60
    data = pd.DataFrame(
        {
            "x1": rng.standard_normal(nobs),
            "x2": rng.standard_normal(nobs),
            "s": np.linspace(-1, 1, nobs),
        }
    )
    data["y"] = (
        1 + data.x1 - 0.5 * data.x2 + np.sin(3 * data.s) + rng.normal(0, 0.2, nobs)
    )
    smoother = BSplines(data["s"], df=6, degree=3, constraints="center")
    model = GLMGam.from_formula("y ~ x1 + x2", data=data, smoother=smoother, alpha=1)
    res = model.fit()
    fitted = np.asarray(res.fittedvalues)
    if kind == "row":
        exog = data.iloc[3]
        exog_smooth = data["s"].to_numpy()[3:4]
        expected = fitted[3:4]
        index = [3]
    else:
        exog = data.iloc[:4].copy()
        exog.loc[1, "x1"] = np.nan
        exog_smooth = data["s"].to_numpy()[:4]
        expected = fitted[:4].copy()
        expected[1] = np.nan
        index = np.arange(4)
    predicted = res.predict(exog, exog_smooth=exog_smooth)
    assert isinstance(predicted, pd.Series)
    assert_allclose(predicted.to_numpy(), expected, rtol=1e-12)
    assert_allclose(predicted.index.to_numpy(), index)


def test_predict_with_mismatched_design_matrix_exog():
    mgr, data, res, _ = _fit_gam_with_formula_exog()
    exog_other = mgr.get_matrices("Plot_treat + Week", data=data, pandas=True)
    with pytest.raises(ValueError, match="different model specification"):
        res.predict(exog=exog_other, exog_smooth=data["Week"].values)


def test_predict_design_matrix_of_other_formula_deprecated():
    # the columns of the other design matrix have the variables of the formula
    mgr = FormulaManager()
    rng = np.random.default_rng(2746)
    data = pd.DataFrame(
        {"z": rng.standard_normal(100), "x": np.linspace(0, 1, 100)}
    )
    data["y"] = data.z + np.sin(3 * data.x) + rng.normal(0, 0.2, 100)
    smoother = BSplines(data["x"], df=6, degree=3, constraints="center")
    model = GLMGam.from_formula("y ~ z", data=data, smoother=smoother, alpha=1)
    res = model.fit()
    exog_smooth = data["x"].to_numpy()[:4]
    expected = res.predict(exog=data.iloc[:4], exog_smooth=exog_smooth)
    exog_other = mgr.get_matrices("z - 1", data=data.iloc[:4], pandas=True)
    with pytest.warns(FutureWarning, match="different model specification"):
        pred = res.predict(exog=exog_other, exog_smooth=exog_smooth)
    assert_allclose(pred, expected, rtol=1e-12)


@pytest.mark.parametrize("as_list", [False, True])
def test_predict_object_exog_na_deprecated(as_list):
    rng = np.random.default_rng(2747)
    x = np.linspace(0, 1, 100)
    exog = np.column_stack((np.ones(100), rng.standard_normal(100)))
    endog = exog @ [1.0, 0.5] + np.sin(3 * x) + rng.normal(0, 0.2, 100)
    smoother = BSplines(x, df=6, degree=3, constraints="center")
    res = GLMGam(endog, exog=exog, smoother=smoother, alpha=1).fit()
    exog_smooth = x[:2]
    new = np.array([[1.0, pd.NA], [1.0, 0.5]], dtype=object)
    expected = res.predict(
        np.array([[1.0, np.nan], [1.0, 0.5]]), exog_smooth=exog_smooth
    )
    if as_list:
        new = new.tolist()
    with pytest.warns(FutureWarning, match="pd.NA in an object exog"):
        pred = res.predict(new, exog_smooth=exog_smooth)
    assert_allclose(pred, expected, rtol=1e-12)


@pytest.fixture(params=["patsy", "formulaic"])
def formula_engine(request, monkeypatch):
    import statsmodels.formula

    pytest.importorskip(request.param)
    monkeypatch.setattr(statsmodels.formula.options, "formula_engine", request.param)
    return request.param


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("kind", ["column", "row"])
def test_predict_formula_exog_series(formula_engine, kind):
    # A Series named as a variable of the formula is a column of that
    # variable, a Series with another name is a row. Both engines give the
    # fitted values in-sample. With formulaic, this raised AttributeError.
    rng = np.random.default_rng(20261214)
    nobs = 50
    data = pd.DataFrame({"x1": rng.standard_normal(nobs), "s": np.linspace(0, 1, nobs)})
    data["y"] = 1 + data["x1"] + np.sin(5 * data["s"]) + rng.normal(0, 0.1, nobs)
    data.index = [f"obs{i}" for i in range(nobs)]
    smoother = BSplines(data["s"], df=6, degree=3, constraints="center")
    res = GLMGam.from_formula("y ~ x1", data=data, smoother=smoother, alpha=1).fit()
    if kind == "column":
        exog = data["x1"].iloc[:5]
        index = data.index[:5]
    else:
        exog = data[["x1"]].iloc[3]
        index = data.index[3:4]
    exog_smooth = data["s"].loc[index].to_numpy()
    predicted = res.predict(exog, exog_smooth=exog_smooth)
    assert list(predicted.index) == list(index)
    assert_allclose(predicted.to_numpy(), res.fittedvalues.loc[index], rtol=1e-12)


def _glmgam_regularized_data():
    rng = np.random.default_rng(20261218)
    nobs = 200
    x = rng.uniform(-2, 2, nobs)
    z = rng.standard_normal(nobs)
    endog = np.sin(x) + 0.5 * z + 0.3 * rng.standard_normal(nobs)
    smoother = BSplines(x, df=[6], degree=[3], constraints="center")
    exog = np.column_stack([np.ones(nobs), z])
    model = GLMGam(endog, exog, smoother=smoother, alpha=2.0)
    design = np.column_stack([exog, smoother.basis])
    # the smoothing penalty of fit is params @ penalty @ params
    penalty = block_diag(np.zeros((2, 2)), 2.0 * smoother.smoothers[0].cov_der2)
    return model, endog, design, penalty


@pytest.mark.parametrize(
    "kwds",
    [{}, {"L1_wt": 0.5}, {"method": "l1_slsqp", "refit": True}],
    ids=["lasso", "elastic_net", "l1_slsqp_refit"],
)
def test_glmgam_fit_regularized_unsupported(kwds):
    # These fits need models with a subset of the columns of exog, which
    # GLMGam cannot build without its smoother. Before, they raised
    # AttributeError.
    model = _glmgam_regularized_data()[0]
    with pytest.raises(NotImplementedError, match="fit_regularized of GLMGam"):
        model.fit_regularized(alpha=0.1, **kwds)


@pytest.mark.parametrize("method", ["ridge", "l1_slsqp"])
@pytest.mark.parametrize("alpha", [0.0, 0.1])
def test_glmgam_fit_regularized_combined_penalty(method, alpha):
    # The ridge and the L1 fit add their penalty to the smoothing penalty.
    # For the Gaussian family with a scale of 1, the function minimized is
    # (ssr / 2 + params @ penalty @ params) / nobs plus the ridge penalty
    # alpha * |params|_2^2 / 2 or the L1 penalty alpha * |params|_1.
    model, endog, design, penalty = _glmgam_regularized_data()
    nobs, k = design.shape
    if method == "ridge":
        # the ridge fit ignores refit
        res = model.fit_regularized(alpha=alpha, L1_wt=0, refit=True)
        # the gradient is zero at the solution of the normal equations
        lhs = design.T @ design + 2 * penalty + nobs * alpha * np.eye(k)
        params = np.linalg.solve(lhs, design.T @ endog)
        # rtol: BFGS stops at a gradient norm of 1e-5 (the default gtol of
        # scipy), which gives relative errors of up to about 1e-4 here
        assert_allclose(res.params, params, rtol=2e-3)
        return
    res = model.fit_regularized(alpha=alpha, method="l1_slsqp")
    # The estimates are the minimum if the coefficients that are not zero
    # solve the normal equations with the gradient alpha * sign of the L1
    # penalty, and the gradient of the other part of the function is
    # smaller than alpha for the coefficients that are zero.
    nonzero = res.params != 0
    signs = np.sign(res.params[nonzero])
    sub = design[:, nonzero]
    lhs = sub.T @ sub + 2 * penalty[np.ix_(nonzero, nonzero)]
    params = np.zeros(k)
    params[nonzero] = np.linalg.solve(lhs, sub.T @ endog - nobs * alpha * signs)
    assert_allclose(res.params, params, rtol=1e-3)
    assert np.all(np.sign(params[nonzero]) == signs)
    grad = design.T @ (endog - design @ params) - 2 * penalty @ params
    assert np.all(np.abs(grad[~nonzero]) < nobs * alpha)
    # with alpha = 0.1, the L1 penalty sets two coefficients to zero
    assert nonzero.sum() == (k if alpha == 0 else k - 2)


@pytest.mark.parametrize("alpha", [0.0, 7.0])
def test_logitgam_fit_regularized_combined_penalty(alpha):
    # The L1 penalty is added to the smoothing penalty of fit, so that the
    # function minimized is -loglike + params @ penalty @ params plus
    # alpha * |params|_1.
    rng = np.random.default_rng(20261218)
    nobs = 200
    x = rng.uniform(-2, 2, nobs)
    endog = (rng.random(nobs) < 1 / (1 + np.exp(-2 * np.sin(x)))).astype(float)
    smoother = BSplines(x, df=[6], degree=[3])
    penalty = 1.5 * smoother.smoothers[0].cov_der2
    model = LogitGam(endog, smoother, alpha=1.5)
    res = model.fit_regularized(alpha=alpha, disp=0)
    # Newton's method for the coefficients that are not zero, with the
    # gradient alpha * sign of the L1 penalty
    nonzero = res.params != 0
    signs = np.sign(res.params[nonzero])
    sub = smoother.basis[:, nonzero]
    sub_penalty = penalty[np.ix_(nonzero, nonzero)]
    params = np.zeros(smoother.basis.shape[1])
    for _ in range(20):
        prob = 1 / (1 + np.exp(-sub @ params[nonzero]))
        grad = sub.T @ (endog - prob) - 2 * sub_penalty @ params[nonzero]
        hess = (sub.T * (prob * (1 - prob))) @ sub + 2 * sub_penalty
        params[nonzero] += np.linalg.solve(hess, grad - alpha * signs)
    # rtol: the relative errors of the slsqp solution are about 1e-5 here
    assert_allclose(res.params, params, rtol=1e-3)
    assert np.all(np.sign(params[nonzero]) == signs)
    # the zero coefficients are optimal
    prob = 1 / (1 + np.exp(-smoother.basis @ params))
    grad = smoother.basis.T @ (endog - prob) - 2 * penalty @ params
    assert np.all(np.abs(grad[~nonzero]) < alpha)
    # with alpha = 7, the L1 penalty sets one coefficient to zero
    assert nonzero.sum() == (5 if alpha == 0 else 4)


@pytest.mark.parametrize("model_class", [GLMGam, LogitGam])
@pytest.mark.parametrize("alpha", [0, 1])
@pytest.mark.parametrize("constraint_format", ["string", "list", "tuple"])
def test_gam_fit_constrained_unsupported(model_class, alpha, constraint_format):
    x = np.linspace(0, 1, 20)
    smoother = BSplines(x, df=[5], degree=[3])
    if model_class is GLMGam:
        model = GLMGam(x**2, exog=np.ones((x.size, 1)), smoother=smoother, alpha=alpha)
    else:
        model = LogitGam(np.arange(x.size) % 2, smoother=smoother, alpha=alpha)
    expression = f"{model.exog_names[0]} = 0.5"
    constraints = {
        "string": expression,
        "list": [expression],
        "tuple": (np.eye(1, model.exog.shape[1]), np.array([0.5])),
    }
    msg = f"fit_constrained is not supported for {model_class.__name__}"
    with pytest.raises(NotImplementedError, match=msg):
        model.fit_constrained(constraints[constraint_format])


def test_glmgam_missing_smooth_variable():
    # NaN in the smooth variable gives NaN basis rows only where it is NaN, so
    # that missing="drop" fits the complete cases, and the default raises
    # MissingDataError. The whole basis was NaN, and missing="drop" raised
    # that all observations were dropped.
    rng = np.random.default_rng(12267)
    nobs = 80
    x = rng.uniform(0, 10, size=nobs)
    exog = np.column_stack((np.ones(nobs), rng.standard_normal(nobs)))
    endog = exog[:, 1] + np.sin(x) + 0.3 * rng.standard_normal(nobs)
    x[[4, 9, 30]] = np.nan
    valid = ~np.isnan(x)
    smoother = BSplines(x, df=6, degree=3)
    res = GLMGam(endog, exog, smoother=smoother, alpha=1.0, missing="drop").fit()
    expected = GLMGam(
        endog[valid],
        exog[valid],
        smoother=BSplines(x[valid], df=6, degree=3),
        alpha=1.0,
    ).fit()
    assert res.nobs == valid.sum()
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.bse, expected.bse, rtol=1e-12)
    assert_allclose(res.fittedvalues, expected.fittedvalues, rtol=1e-12)
    with pytest.raises(MissingDataError, match="exog contains inf or nans"):
        GLMGam(endog, exog, smoother=smoother, alpha=1.0)


def test_scalar_results_are_python_floats():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 60)
    y = np.sin(4 * x) + 0.1 * rng.normal(size=60)
    smoother = BSplines(x, df=[6], degree=[3])
    res = GLMGam(y, np.ones(60), smoother=smoother, alpha=0.1).fit()
    for name in ("scale", "df_model", "df_resid"):
        assert type(getattr(res, name)) is float
