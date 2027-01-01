
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import linalg, sparse, stats

from statsmodels import robust
import statsmodels.robust.covariance as robcov
import statsmodels.robust.norms as robnorms
import statsmodels.robust.scale as robscale
from statsmodels.robust.tools import scale_bias_cov_biw

from .results import results_cov as res_cov
from .results.results_robust_r import results_r

cur_dir = Path(__file__).parent.resolve()

file_name = "hbk.csv"
file_path = Path(cur_dir).joinpath("results", file_name)

dta_hbk = pd.read_csv(file_path)


def test_mahalanobis():
    rs = np.random.RandomState(987676453)
    x = rs.randn(10, 3)

    d1 = (x**2).sum(1)
    d0 = robcov.mahalanobis(x, np.eye(3))
    assert_allclose(d0, d1, rtol=1e-10)
    d2 = robcov.mahalanobis(x, cov_inv=np.eye(3))
    assert_allclose(d2, d1, rtol=1e-10)

    d3 = robcov.mahalanobis(x, 2 * np.eye(3))
    assert_allclose(d3, 0.5 * d1, rtol=1e-10)
    d4 = robcov.mahalanobis(x, cov_inv=2 * np.eye(3))
    assert_allclose(d4, 2 * d1, rtol=1e-10)


@pytest.mark.parametrize(
    "container", [sparse.csr_matrix, sparse.coo_matrix, sparse.csc_array]
)
def test_mahalanobis_sparse_cov_inv_deprecated(container):
    x = np.random.default_rng(12345).standard_normal((10, 3))
    cov_inv = np.diag([1.0, 2.0, 4.0])
    with pytest.warns(FutureWarning, match="sparse cov_inv is deprecated") as rec:
        d = robcov.mahalanobis(x, cov_inv=container(cov_inv))
    assert rec[0].filename == __file__
    assert type(d) is np.ndarray
    assert_allclose(d, (x**2) @ [1.0, 2.0, 4.0], rtol=1e-12)


def test_mahalanobis_requires_cov():
    with pytest.raises(ValueError, match="either cov or cov_inv needs to be given"):
        robcov.mahalanobis(np.ones((5, 2)))


@pytest.mark.parametrize("sqrt", [False, True])
@pytest.mark.parametrize("form", ["DataFrame", "Float64", "list"])
def test_mahalanobis_cov_inv_array_like(form, sqrt):
    # A DataFrame cov_inv gave a Series (object dtype for Float64, where
    # sqrt=True raised), and a list raised AttributeError
    rng = np.random.default_rng(40312)
    x = rng.standard_normal((10, 3))
    cov = np.array([[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.5]])
    cov_inv = np.linalg.inv(cov)
    frame = pd.DataFrame(cov_inv, columns=["a", "b", "c"])
    alt = {
        "DataFrame": frame,
        "Float64": frame.astype("Float64"),
        "list": cov_inv.tolist(),
    }[form]
    expected = np.einsum("ij,jk,ik->i", x, cov_inv, x)
    if sqrt:
        expected = np.sqrt(expected)
    d = robcov.mahalanobis(x, cov_inv=alt, sqrt=sqrt)
    assert type(d) is np.ndarray
    assert d.dtype == np.float64
    assert_allclose(d, expected, rtol=1e-12)
    assert_allclose(d, robcov.mahalanobis(x, cov_inv=cov_inv, sqrt=sqrt), rtol=1e-15)


class TestOGKMad:

    @classmethod
    def setup_class(cls):

        cls.res1 = robcov.cov_ogk(dta_hbk, rescale=False, ddof=0, reweight=0.9)
        cls.res2 = res_cov.results_ogk_mad

    def test(self):
        res1 = self.res1
        res2 = self.res2
        assert_allclose(res1.cov, res2.cov, rtol=1e-10)
        assert_allclose(res1.mean, res2.center, rtol=1e-10)
        assert_allclose(res1.cov_raw, res2.cov_raw, rtol=1e-8)
        assert_allclose(res1.loc_raw, res2.center_raw, rtol=1e-8)


class TestOGKTau(TestOGKMad):

    @classmethod
    def setup_class(cls):
        # the location of rrcov is the weighted mean of the tau scale
        cls.res1 = robcov.cov_ogk(
            dta_hbk,
            scale_func=lambda x: robscale.scale_tau(x)[1],
            loc_func=lambda x: robscale.scale_tau(x)[0],
            rescale=False,
            ddof=0,
            reweight=0.9,
        )
        cls.res2 = res_cov.results_ogk_tau


# R robustbase, see results/generate_results_cov_ogk_tyler.R
_results_r = pd.read_csv(Path(cur_dir) / "results" / "results_cov_ogk_tyler.csv")
RESULTS_OGK_TYLER_R = {
    name: np.squeeze(group.iloc[:, 1:].to_numpy())
    for name, group in _results_r.groupby("name")
}


@pytest.mark.parametrize("reweight", [0.9, 0.975])
@pytest.mark.parametrize("scale", ["mad", "scaleTau2"])
def test_cov_ogk_robustbase(scale, reweight):
    key = f"ogk {scale} {reweight}"
    loc_raw, cov_raw, mean, cov = (
        RESULTS_OGK_TYLER_R[f"{key} {name}"]
        for name in ["loc_raw", "cov_raw", "mean", "cov"]
    )
    n_inlier, factor = RESULTS_OGK_TYLER_R[f"{key} n_factor"][:2]
    kwds = {"reweight": reweight}
    if scale == "scaleTau2":
        kwds["scale_func"] = lambda x: robscale.scale_tau(x)[1]
        kwds["loc_func"] = lambda x: robscale.scale_tau(x)[0]

    # covOGK divides by the number of inliers and has no consistency factors
    res = robcov.cov_ogk(dta_hbk, rescale=False, rescale_raw=False, ddof=0, **kwds)
    assert res.mask.sum() == n_inlier
    assert_allclose(res.loc_raw, loc_raw, rtol=1e-10)
    assert_allclose(res.cov_raw, cov_raw, rtol=1e-9)
    assert_allclose(res.mean, mean, rtol=1e-10)
    assert_allclose(res.cov, cov, rtol=1e-10)

    # the default uses ddof=1 and the consistency factor at the normal
    # distribution, .MCDcons in robustbase
    res = robcov.cov_ogk(dta_hbk, **kwds)
    assert_allclose(res.scale_factor, factor, rtol=1e-12)
    assert_allclose(res.cov, cov * factor * n_inlier / (n_inlier - 1), rtol=1e-10)


@pytest.mark.parametrize("normalize", ["normal", "weights"])
def test_cov_tyler_size_r(normalize):
    x = dta_hbk.to_numpy()
    res = robcov.cov_tyler(x - np.median(x, 0), normalize=normalize)
    assert_allclose(res.cov, RESULTS_OGK_TYLER_R[f"tyler {normalize}"], rtol=1e-10)


def test_cov_tyler_regularized_r():
    x = dta_hbk.to_numpy()
    x = x - np.median(x, 0)
    res = robcov.cov_tyler_regularized(x, shrinkage_factor=0.2)
    assert_allclose(res.cov, RESULTS_OGK_TYLER_R["regularized 0.2"], rtol=1e-10)
    res = robcov.cov_tyler_regularized(x)
    shrinkage = RESULTS_OGK_TYLER_R["regularized shrinkage"][0]
    assert_allclose(res.shrinkage_factor, shrinkage, rtol=1e-10)
    assert_allclose(res.cov, RESULTS_OGK_TYLER_R["regularized plug-in"], rtol=1e-10)


def test_cov_tyler_normalize_normal():
    # normalize="normal" rescales the scatter matrix so that the median of the
    # squared Mahalanobis distances is the median of the chi2(k) distribution,
    # which makes it consistent for the covariance of normal data. The
    # rescaled matrix was computed and discarded.
    rng = np.random.default_rng(31416)
    loadings = np.array([[2.0, 0, 0], [-1.0, 1.0, 0], [0.5, 0.3, 0.5]])
    x = rng.standard_normal((20000, 3)) @ loadings.T
    res = robcov.cov_tyler(x, normalize="normal")
    res_raw = robcov.cov_tyler(x)
    d = robcov.mahalanobis(x, res.cov)
    assert_allclose(np.median(d), stats.chi2.ppf(0.5, 3), rtol=1e-10)
    # the same shape as the unnormalized scatter matrix
    ratio = res.cov / res_raw.cov
    assert_allclose(ratio, ratio[0, 0], rtol=1e-10)
    # consistent at the normal distribution
    assert_allclose(res.cov, loadings @ loadings.T, rtol=0.05, atol=0.05)


def test_cov_tyler_normalize_weights():
    # Tyler's weights-based estimate of scale, Ollila, Palomar and Pascal
    # (2023) eq. (6): eta = 1 / mean(w_i) with w_i = k / (x_i' V^-1 x_i) for
    # Tyler's shape matrix V with trace k, and the result is eta * V. The
    # result had the extra factor trace(c) / k of the unnormalized matrix c.
    rng = np.random.default_rng(31417)
    loadings = np.array([[2.0, 0, 0], [-1.0, 1.0, 0], [0.5, 0.3, 0.5]])
    x = rng.standard_t(3, size=(200, 3)) @ loadings.T
    k_vars = x.shape[1]
    res = robcov.cov_tyler(x, normalize="weights")
    shape = robcov.cov_tyler(x, normalize="trace").cov
    w = k_vars / np.einsum("ij,jk,ik->i", x, np.linalg.inv(shape), x)
    assert_allclose(res.cov, shape / w.mean(), rtol=1e-10)
    # scale equivariant, and independent of the starting matrix
    res10 = robcov.cov_tyler(10 * x, normalize="weights")
    assert_allclose(res10.cov, 100 * res.cov, rtol=1e-10)
    res_start = robcov.cov_tyler(x, start_cov=5 * np.eye(3), normalize="weights")
    assert_allclose(res_start.cov, res.cov, rtol=1e-10)


@pytest.mark.parametrize("normalize", [False, "trace", "det", "normal", "weights"])
def test_cov_tyler_maxiter_zero(normalize):
    # maxiter=0 returns the normalized starting matrix. With "weights" it
    # raised UnboundLocalError, and "trace" and "det" divided start_cov in
    # place.
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    start = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 3.0]])
    start_copy = start.copy()
    res = robcov.cov_tyler(x, start_cov=start, normalize=normalize, maxiter=0)
    assert res.n_iter == 0
    assert_allclose(start, start_copy, rtol=1e-15)
    d2 = np.einsum("ij,jk,ik->i", x, np.linalg.inv(start), x)
    expected = {
        False: start,
        "trace": start * 3 / np.trace(start),
        "det": start / np.linalg.det(start) ** (1 / 3),
        "normal": start * np.median(d2) / stats.chi2.ppf(0.5, 3),
        # the weights 3 / d2 of the starting matrix
        "weights": start / np.mean(3 / d2),
    }[normalize]
    assert_allclose(res.cov, expected, rtol=1e-12)


@pytest.mark.parametrize("maxiter", [-1, -10])
@pytest.mark.parametrize("normalize", [False, "weights"])
def test_cov_tyler_negative_maxiter_deprecated(normalize, maxiter):
    # A negative maxiter means no iteration, as maxiter=0, and warns until
    # it raises after statsmodels 0.18
    import warnings

    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = robcov.cov_tyler(x, normalize=normalize, maxiter=0)
    with pytest.warns(FutureWarning, match="maxiter must be non-negative") as rec:
        res = robcov.cov_tyler(x, normalize=normalize, maxiter=maxiter)
    assert len(rec) == 1
    assert rec[0].filename == __file__
    assert res.n_iter == 0
    assert_allclose(res.cov, expected.cov, rtol=1e-13)


@pytest.mark.parametrize("rows", [[7], [5, 9]])
@pytest.mark.parametrize("maxiter", [1, 100])
@pytest.mark.parametrize("normalize", [False, "weights"])
def test_cov_tyler_zero_row_raises(normalize, maxiter, rows):
    # The weight k / (x_i' V^-1 x_i) of a row of zeros is infinite. The
    # estimate was nan after one iteration, and later iterations raised in
    # the Cholesky decomposition.
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy().copy()
    x[rows] = 0
    match = rf"data has {len(rows)} row\(s\) of zeros, the first at index {rows[0]}"
    with pytest.raises(ValueError, match=match):
        robcov.cov_tyler(x, normalize=normalize, maxiter=maxiter)
    # rows with some zeros are fine
    x[rows] = [0.0, 0.0, 1.0]
    res = robcov.cov_tyler(x, normalize="trace", maxiter=maxiter)
    assert_allclose(np.trace(res.cov), 3, rtol=1e-12)


@pytest.mark.parametrize("start_cov", [None, np.diag([1.0, 2.0, 4.0])])
@pytest.mark.parametrize("normalize", [False, None, "trace", "det"])
def test_cov_tyler_zero_row_maxiter_zero_deprecated(normalize, start_cov):
    # no iteration, so that the weights of the rows of zeros are not used
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy().copy()
    x[7] = 0
    expected = start_cov
    if expected is None:
        expected = np.diag(robscale.mad(x, center=0) ** 2)
    if normalize == "trace":
        expected = expected * 3 / np.trace(expected)
    elif normalize == "det":
        expected = expected / np.linalg.det(expected) ** (1 / 3)
    with pytest.warns(FutureWarning, match="Rows of zeros in data") as rec:
        res = robcov.cov_tyler(x, start_cov=start_cov, normalize=normalize, maxiter=0)
    assert rec[0].filename == __file__
    assert res.n_iter == 0
    assert_allclose(res.cov, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "zero, normalize",
    [
        (1, "normal"),
        (1, "weights"),
        # the mad is zero, so that the starting matrix is zero
        (50, False),
    ],
)
def test_cov_tyler_zero_row_maxiter_zero_raises(zero, normalize):
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy().copy()
    x[:zero] = 0
    with pytest.raises(ValueError, match=rf"data has {zero} row\(s\) of zeros"):
        robcov.cov_tyler(x, normalize=normalize, maxiter=0)


def test_cov_tyler_array_like():
    x = dta_hbk.to_numpy()
    res = robcov.cov_tyler(x, normalize="det")
    s0 = np.diag(robscale.mad(x, center=0) ** 2)
    res_conv = robcov.cov_tyler(
        dta_hbk, start_cov=s0.tolist(), normalize="det", maxiter=100.0, eps=1e-13
    )
    assert res_conv.n_iter == res.n_iter
    assert_allclose(res_conv.cov, res.cov, rtol=1e-13)


@pytest.mark.parametrize(
    "kwds, error, match",
    [
        ({"data": np.ones(10)}, ValueError, "data must have 2 dimensions"),
        ({"start_cov": np.eye(3)}, ValueError, "start_cov"),
        ({"normalize": True}, TypeError, "normalize"),
        ({"normalize": "Trace"}, ValueError, "normalize must be one of"),
        ({"maxiter": 2.5}, TypeError, "maxiter"),
        ({"eps": "1e-10"}, TypeError, "eps"),
    ],
    ids=["1d-data", "start_cov", "normalize-bool", "normalize-case", "maxiter", "eps"],
)
def test_cov_tyler_invalid_arguments_raise(kwds, error, match):
    kwds = {"data": dta_hbk.to_numpy(), **kwds}
    with pytest.raises(error, match=match):
        robcov.cov_tyler(**kwds)


def test_tyler():

    # > library(ICSNP)
    # > resty = tyler.shape(hbk, location = ccogk$center, eps=1e-13,
    # print.it=TRUE)
    # [1] "convergence was reached after 55 iterations"

    res2 = np.array(
        [
            [
                1.277856643343122,
                0.298374848328023,
                0.732491311584908,
                0.232045093295329,
            ],
            [
                0.298374848328023,
                1.743589223324287,
                1.220675037619406,
                0.212549156887607,
            ],
            [
                0.732491311584907,
                1.220675037619407,
                2.417486791841682,
                0.295767635758891,
            ],
            [
                0.232045093295329,
                0.212549156887607,
                0.295767635758891,
                0.409157014373402,
            ],
        ]
    )

    # center is from an OGK version
    center = np.array(
        [
            1.5583333333333333,
            1.8033333333333335,
            1.6599999999999999,
            -0.0866666666666667,
        ]
    )
    k_vars = len(center)

    res1 = robcov.cov_tyler(dta_hbk.to_numpy() - center, normalize="trace")
    assert_allclose(np.trace(res1.cov), k_vars, rtol=1e-13)
    cov_det = res1.cov / np.linalg.det(res1.cov) ** (1.0 / k_vars)
    assert_allclose(cov_det, res2, rtol=1e-11)
    assert res1.n_iter == 56

    res1 = robcov.cov_tyler(dta_hbk.to_numpy() - center, normalize="det")
    assert_allclose(np.linalg.det(res1.cov), 1, rtol=1e-13)
    assert_allclose(res1.cov, res2, rtol=1e-11)
    assert res1.n_iter == 56

    res1 = robcov.cov_tyler(dta_hbk.to_numpy() - center, normalize="normal")
    cov_det = res1.cov / np.linalg.det(res1.cov) ** (1.0 / k_vars)
    assert_allclose(cov_det, res2, rtol=1e-11)
    assert res1.n_iter == 56

    res1 = robcov.cov_tyler(dta_hbk.to_numpy() - center)
    cov_det = res1.cov / np.linalg.det(res1.cov) ** (1.0 / k_vars)
    assert_allclose(cov_det, res2, rtol=1e-11)
    assert res1.n_iter == 56


def _tyler_data(seed, nobs=80):
    # centered multivariate t data, the mean of Tyler's estimator is zero
    rng = np.random.default_rng(seed)
    loadings = np.array([[2.0, 0, 0], [-1.0, 1.0, 0], [0.5, 0.3, 0.5]])
    return rng.standard_t(3, size=(nobs, 3)) @ loadings.T


def test_cov_tyler_start_cov_and_maxiter():
    x = _tyler_data(1618)
    nobs, k_vars = x.shape
    s0 = np.diag(robscale.mad(x, center=0) ** 2)

    # The Tyler step is homogeneous of degree one in the scatter matrix, so a
    # rescaled starting matrix rescales the solution.
    res = robcov.cov_tyler(x)
    res2 = robcov.cov_tyler(x, start_cov=2 * s0)
    assert res.n_iter < 100
    assert res2.n_iter < 100
    assert_allclose(res2.cov, 2 * res.cov, rtol=1e-10)

    # one step from the default start, (k / n) sum x_i x_i' / (x_i' S0^-1 x_i)
    res1 = robcov.cov_tyler(x, maxiter=1)
    d = np.einsum("ij,jk,ik->i", x, np.linalg.inv(s0), x)
    assert res1.n_iter == 1
    assert_allclose(res1.cov, k_vars / nobs * (x.T / d) @ x, rtol=1e-12)


def test_cov_tyler_invalid_normalize_raises():
    with pytest.raises(ValueError, match="normalize"):
        robcov.cov_tyler(_tyler_data(1619), normalize="frobenius")


def test_cov_ms():
    # use CovM as local CovS

    # > CovSest(x)  using package rrcov
    # same result with > CovSest(x, method="sdet")
    # but scale difers with method="biweight"
    mean_r = np.array([1.53420879676, 1.82865741024, 1.65565146981])
    cov_r = np.array(
        [
            [1.8090846049573, 0.0479283121828, 0.2446369025717],
            [0.0479283121828, 1.8189886310494, 0.2513025527579],
            [0.2446369025717, 0.2513025527579, 1.7287983150484],
        ]
    )

    scale2_r = np.linalg.det(cov_r) ** (1 / 3)
    shape_r = cov_r / scale2_r
    scale_r = np.sqrt(scale2_r)

    exog_df = dta_hbk[["X1", "X2", "X3"]]
    mod = robcov.CovM(exog_df)
    # with default start, default start could get wrong local optimum
    res = mod.fit()
    assert_allclose(res.mean, mean_r, rtol=1e-5)
    assert_allclose(res.shape, shape_r, rtol=1e-5)
    assert_allclose(res.cov, cov_r, rtol=1e-5)
    assert_allclose(res.scale, scale_r, rtol=1e-5)

    # with results start
    res = mod.fit(start_mean=mean_r, start_shape=shape_r, start_scale=scale_r)
    assert_allclose(res.mean, mean_r, rtol=1e-5)
    assert_allclose(res.shape, shape_r, rtol=1e-5)
    assert_allclose(res.cov, cov_r, rtol=1e-5)
    assert_allclose(res.scale, scale_r, rtol=1e-5)

    mod_s = robcov.CovDetS(exog_df)
    res = mod_s.fit()
    assert_allclose(res.mean, mean_r, rtol=1e-5)
    assert_allclose(res.shape, shape_r, rtol=1e-5)
    assert_allclose(res.cov, cov_r, rtol=1e-5)
    assert_allclose(res.scale, scale_r, rtol=1e-5)


def test_covm_method_not_implemented_raises():
    with pytest.raises(ValueError, match="method MM option not recognize"):
        robcov.CovM(dta_hbk, method="MM")


# rrcov CovSest(x) of the columns X1, X2, X3 of hbk, as in test_cov_ms
covsest_hbk_mean_r = np.array([1.53420879676, 1.82865741024, 1.65565146981])
covsest_hbk_cov_r = np.array(
    [
        [1.8090846049573, 0.0479283121828, 0.2446369025717],
        [0.0479283121828, 1.8189886310494, 0.2513025527579],
        [0.2446369025717, 0.2513025527579, 1.7287983150484],
    ]
)


@pytest.mark.parametrize(
    "fit_kwds",
    [
        # every start iterated to convergence, the best start is not refit
        {"maxiter_step": 100, "maxiter": 100},
        # the defaults given explicitly, h_start = 75 // 2 + 1
        {
            "h_start": 38,
            "mean_func": robcov.median,
            "scale_func": robscale.mad,
            "options_start": {},
        },
        {"mean_func": lambda x: np.mean(x, axis=0)},
        {"scale_func": robscale.qn_scale},
        {"options_start": {"scale_func": robscale.qn_scale}},
    ],
    ids=["no-refit", "explicit-defaults", "mean_func", "scale_func", "options_start"],
)
def test_covdets_fit_options(fit_kwds):
    # The options change the standardization and the starting sets, but the
    # estimate of the hbk data is the same S-estimate.
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    res = robcov.CovDetS(x).fit(**fit_kwds)
    assert res.converged
    assert_allclose(res.mean, covsest_hbk_mean_r, rtol=1e-5)
    assert_allclose(res.cov, covsest_hbk_cov_r, rtol=1e-5)
    # the standardization uses mean_func and scale_func
    mean_func = fit_kwds.get("mean_func", robcov.median)
    scale_func = fit_kwds.get("scale_func", robscale.mad)
    assert_allclose(res.tmean, mean_func(x), rtol=1e-13)
    assert_allclose(res.tscale, scale_func(x), rtol=1e-13)
    if fit_kwds.get("options_start"):
        # the standardization of the starting sets changes the scales of the
        # estimates after one iteration
        res1 = robcov.CovDetS(x).fit(maxiter_step=1, **fit_kwds)
        res0 = robcov.CovDetS(x).fit(maxiter_step=1)
        assert not np.allclose(res1.scale_all, res0.scale_all, rtol=1e-3)


def test_covdetmcd():

    # results from rrcov
    # > cdet = CovMcd(x = hbk, raw.only = TRUE, nsamp = "deterministic",
    #                 use.correction=FALSE)
    cov_dmcd_r = np.array(
        """
    2.2059619213639   0.0223939863695   0.7898958050933   0.4060613360808
    0.0223939863695   1.1384166802155   0.4315534571891  -0.2344041030201
    0.7898958050933   0.4315534571891   1.8930117467493  -0.3292893001459
    0.4060613360808  -0.2344041030201  -0.3292893001459   0.6179686100845
    """.split(),
        float,
    ).reshape(4, 4)

    mean_dmcd_r = np.array([1.7725, 2.2050, 1.5375, -0.0575])

    mod = robcov.CovDetMCD(dta_hbk)
    res = mod.fit(40, maxiter_step=100, reweight=False)
    assert_allclose(res.mean, mean_dmcd_r, rtol=1e-5)
    assert_allclose(res.cov, cov_dmcd_r, rtol=1e-5)

    # with reweighting
    # covMcd(x = hbk, nsamp = "deterministic", use.correction = FALSE)
    # iBest: 5; C-step iterations: 7, 7, 7, 4, 6, 6
    # Log(Det.):  -2.42931967153

    mean_dmcdw_r = np.array(
        [1.5338983050847, 1.8322033898305, 1.6745762711864, -0.0728813559322]
    )
    cov_dmcdw_r = np.array(
        """
    1.5677744869295   0.09285770205078   0.252076010128   0.13873444408300
    0.0928577020508   1.56769177397171   0.224929617385  -0.00516128856542
    0.2520760101278   0.22492961738467   1.483829106079  -0.20275013775619
    0.1387344440830  -0.00516128856542  -0.202750137756   0.43326701543885
    """.split(),
        float,
    ).reshape(4, 4)

    mod = robcov.CovDetMCD(dta_hbk)
    res = mod.fit(40, maxiter_step=100)  # default is reweight=True
    assert_allclose(res.mean, mean_dmcdw_r, rtol=1e-5)
    # robustbase before 0.99-0 used a different trimming correction, compare
    # only shape (using trace for simplicity). test_covdetmcd_covmcd compares
    # the covariance with a newer version.
    shape = res.cov / np.trace(res.cov)
    shape_r = cov_dmcdw_r / np.trace(cov_dmcdw_r)
    assert_allclose(shape, shape_r, rtol=1e-5)


# rrcov CovMcd(x = hbk, raw.only = TRUE, nsamp = "deterministic",
#              use.correction=FALSE), as in test_covdetmcd
covmcd_hbk_mean_r = np.array([1.7725, 2.2050, 1.5375, -0.0575])
covmcd_hbk_cov_r = np.array(
    [
        [2.2059619213639, 0.0223939863695, 0.7898958050933, 0.4060613360808],
        [0.0223939863695, 1.1384166802155, 0.4315534571891, -0.2344041030201],
        [0.7898958050933, 0.4315534571891, 1.8930117467493, -0.3292893001459],
        [0.4060613360808, -0.2344041030201, -0.3292893001459, 0.6179686100845],
    ]
)


@pytest.mark.parametrize(
    "h, fit_kwds",
    [
        # the default h is (nobs + k_vars + 1) // 2 = 40
        (None, {}),
        # the defaults given explicitly, h_start = 75 // 2 + 1
        (
            40,
            {
                "h_start": 38,
                "mean_func": robcov.median,
                "scale_func": robscale.mad,
                "options_start": {},
            },
        ),
        (40, {"mean_func": lambda x: np.mean(x, axis=0)}),
        (40, {"scale_func": robscale.qn_scale}),
        (40, {"options_start": {"scale_func": robscale.qn_scale}}),
    ],
    ids=["h-none", "explicit-defaults", "mean_func", "scale_func", "options_start"],
)
def test_covdetmcd_fit_options(h, fit_kwds):
    # The options change the standardization and the starting sets, but the
    # raw estimate of the hbk data is the same MCD estimate.
    x = dta_hbk.to_numpy()
    res = robcov.CovDetMCD(x).fit(h, reweight=False, **fit_kwds)
    assert_allclose(res.mean, covmcd_hbk_mean_r, rtol=1e-5)
    assert_allclose(res.cov, covmcd_hbk_cov_r, rtol=1e-5)
    # the standardization uses mean_func and scale_func
    mean_func = fit_kwds.get("mean_func", robcov.median)
    scale_func = fit_kwds.get("scale_func", robscale.mad)
    assert_allclose(res.tmean, mean_func(x), rtol=1e-13)
    assert_allclose(res.tscale, scale_func(x), rtol=1e-13)
    if fit_kwds.get("options_start"):
        # the standardization of the starting sets changes their determinants
        res0 = robcov.CovDetMCD(x).fit(h, reweight=False)
        assert not np.allclose(res.det_all, res0.det_all, rtol=1e-3)


def test_covdetmcd_cstep_iterations():
    x = dta_hbk.to_numpy()
    nobs, k_vars = x.shape
    h = 40
    mod = robcov.CovDetMCD(x)

    # A C-step does not increase the determinant of the covariance of the
    # h-subset (Rousseeuw and Van Driessen 1999), so the determinants of all
    # starting sets decrease with the number of C-steps.
    det = [
        mod.fit(h, maxiter_step=m, maxiter=m, reweight=False).det_all
        for m in (1, 2, 100)
    ]
    assert np.all(det[1] <= det[0] * (1 + 1e-12))
    assert np.all(det[2] <= det[1] * (1 + 1e-12))
    assert np.any(det[1] < det[0] * (1 - 1e-2))

    # without the refit, the best start has the smallest determinant
    res1 = mod.fit(h, maxiter_step=1, maxiter=1, reweight=False)
    assert res1.converged is None
    assert res1.idx_best == np.argmin(res1.det_all)
    assert_allclose(res1.det_subset, res1.det_all.min(), rtol=1e-13)

    # With fewer C-steps for the starts than for the best start, the best
    # start is iterated to a fixed point: the estimate is the mean and the
    # rescaled covariance of the h observations with the smallest distances.
    res = mod.fit(h, maxiter_step=1, reweight=False)
    assert res.converged
    d = robcov.mahalanobis(x - res.mean, res.cov)
    idx = np.argsort(d)[:h]
    frac = h / nobs
    fac = frac / stats.chi2.cdf(stats.chi2.ppf(frac, k_vars), k_vars + 2)
    cov_h = np.cov(x[idx].T)
    assert_allclose(res.mean, x[idx].mean(0), rtol=1e-12)
    assert_allclose(res.cov, fac * cov_h, rtol=1e-12)
    assert_allclose(res.det_subset, np.linalg.det(cov_h), rtol=1e-12)


def test_naive_ledoit_wolf_shrinkage():
    # GH-10368: the shrinkage target mu * I was missing, so that the result
    # was s * S instead of (1 - s) * S + s * mu * I.
    # Reference values from scikit-learn 1.9.1
    # >>> from sklearn.covariance import ledoit_wolf
    # >>> x = np.sin(np.arange(1.0, 25.0)).reshape(6, 4) * [1.0, 2.0, 3.0, 4.0]
    # >>> cov_sk, s = ledoit_wolf(x, assume_centered=True)  # s = 0.1837
    # >>> cov_sk_wide, s = ledoit_wolf(x[:3], assume_centered=True)  # s = 0.3020
    # >>> cov_sk_mean, s = ledoit_wolf(x)  # centered at the mean, s = 0.2150
    x = np.sin(np.arange(1.0, 25.0)).reshape(6, 4) * [1.0, 2.0, 3.0, 4.0]
    cov_sk = np.array(
        """
        1.2191580449982553  0.5277798166688882 -0.6131189647120341 -1.9389452077521723
        0.5277798166688882  2.2240825250612843  0.8390380551559709 -1.7800250513761013
       -0.6131189647120341  0.8390380551559709  3.9289838866958187  2.9315807039718345
       -1.9389452077521723 -1.7800250513761013  2.9315807039718345  8.513514012094985
        """.split(),
        float,
    ).reshape(4, 4)
    cov_sk_wide = np.array(
        """
        1.6537393783557195  0.37641044115167954 -0.6445260481866113 -1.6814579757095078
        0.37641044115167954 2.3531447364553637  0.6823312099602171 -1.2521386039850808
       -0.6445260481866113  0.6823312099602171  4.275095455868162   3.014773802129567
       -1.6814579757095078 -1.2521386039850808  3.014773802129567   8.083503772853819
        """.split(),
        float,
    ).reshape(4, 4)

    cov_sk_mean = np.array(
        """
        1.3069045522207179  0.49941085732934765 -0.5800578609689707 -1.8345726475079638
        0.49941085732934765 2.2721762731213047  0.8171635509777809 -1.6795400890559036
       -0.5800578609689707  0.8171635509777809  3.9084387296080854  2.7813397937792352
       -1.8345726475079638 -1.6795400890559036  2.7813397937792352  8.210170749503536
        """.split(),
        float,
    ).reshape(4, 4)

    res = robcov._naive_ledoit_wolf_shrinkage(x, 0)
    assert_allclose(res.cov, cov_sk, rtol=1e-13)

    # the shrinkage intensity uses the centered data
    res = robcov._naive_ledoit_wolf_shrinkage(x, x.mean(0))
    assert_allclose(res.cov, cov_sk_mean, rtol=1e-13)

    # fewer observations than variables, the second moment matrix is singular
    # and the shrinkage estimate is positive definite
    res = robcov._naive_ledoit_wolf_shrinkage(x[:3], 0)
    assert_allclose(res.cov, cov_sk_wide, rtol=1e-13)
    assert np.linalg.eigvalsh(res.cov).min() > 0.1


@pytest.mark.parametrize(
    "x",
    [
        # x'x / 4 is the identity matrix
        np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]),
        np.array([[1.0], [2.0], [3.0]]),
        np.zeros((5, 3)),
    ],
    ids=["identity", "one variable", "zero"],
)
def test_naive_ledoit_wolf_shrinkage_spherical(x):
    # The empirical covariance is mu * I, so that delta is 0 and the
    # shrinkage was 0 / 0 = nan. The estimate is the empirical covariance.
    res = robcov._naive_ledoit_wolf_shrinkage(x, 0)
    assert_allclose(res.cov, x.T.dot(x) / x.shape[0], rtol=1e-13)


@pytest.mark.parametrize(
    "name, fields",
    [
        (
            "CovIterResult",
            (
                "cov",
                "mean",
                "weights",
                "mahalanobis",
                "scale_factor",
                "n_iter",
                "converged",
                "method",
                "weights_func",
            ),
        ),
        ("CovStartingResult", ("cov", "mean", "method")),
        ("NaiveLedoitWolfResult", ("cov", "method")),
    ],
)
def test_private_result_names_deprecated(name, fields):
    # Public names in 0.15.0 of named tuples that only private functions
    # return
    match = f"robust.covariance.{name} is deprecated"
    with pytest.warns(FutureWarning, match=match) as rec:
        cls = getattr(robcov, name)
    # the warning points at the caller
    assert rec[0].filename == __file__
    assert cls is getattr(robcov, f"_{name}")
    assert cls._fields == fields


def test_private_result_names_not_deprecated():
    # the private functions return the private classes without a warning
    x = np.sin(np.arange(1.0, 25.0)).reshape(8, 3)
    res = robcov._naive_ledoit_wolf_shrinkage(x, 0)
    assert type(res) is robcov._NaiveLedoitWolfResult
    assert_allclose(res.cov.trace(), np.sum(x**2) / 8, rtol=1e-13)
    with pytest.raises(AttributeError, match="has no attribute 'not_a_name'"):
        robcov.not_a_name  # noqa: B018


@pytest.mark.slow
def test_cov_starting_small_nobs():
    # the first deterministic starting percentile is
    # 200 * (k_vars + 2) / nobs, which is above 100 when
    # nobs < 2 * k_vars + 4, so np.percentile raised a ValueError.
    # The first starting subset should then fall back to the full sample.
    rng = np.random.default_rng(10241)
    x = rng.standard_normal((60, 30))
    k_vars = x.shape[1]

    starts = robcov._cov_starting(x)
    assert_allclose(starts[0].mean, x.mean(axis=0))
    assert_allclose(starts[0].cov, np.cov(x.T))
    assert np.linalg.matrix_rank(starts[0].cov) == k_vars

    # with standardization, the full-sample start is rotated back to the
    # covariance of the original data
    starts_std = robcov._cov_starting(x, standardize=True, retransform=True)
    assert_allclose(starts_std[0], np.cov(x.T))

    # the estimators that use the starting sets should not raise
    for res in (
        robcov.CovDetMCD(x).fit(45),
        robcov.CovDetS(x).fit(),
        robcov.CovDetMM(x).fit(),
    ):
        assert res.cov.shape == (30, 30)
        assert np.isfinite(res.cov).all()
        assert np.linalg.eigvalsh(res.cov).min() > 0


def test_cov_starting_keeps_trimmed_starts():
    # starts must not be dropped when a trim retains at most k_vars
    # observations; that happens at sizes where the estimator already
    # worked on main, e.g. n=100, k=30 has 25 observations in the
    # 25% trim. All four percentile trims contribute four starts each,
    # plus six global starts.
    rng = np.random.default_rng(10242)
    starts = robcov._cov_starting(rng.standard_normal((100, 30)))
    assert len(starts) == 22
    # rank-deficient trimmed starts are retained and used for ranking
    ranks = [np.linalg.matrix_rank(start.cov) for start in starts]
    assert min(ranks) < 30


def test_mahalanobis_singular_cov():
    # a rank-deficient starting covariance must not abort the candidate, the
    # pseudo-inverse of the covariance is used
    rng = np.random.default_rng(10243)
    x = rng.standard_normal((40, 5))

    # the pseudo-inverse of the zero matrix is zero
    d = robcov.mahalanobis(x, cov=np.zeros((5, 5)))
    assert_allclose(d, 0, atol=1e-15)

    # diagonal rank 3 covariance, only the first three coordinates count
    d = robcov.mahalanobis(x, cov=np.diag([1.0, 1.0, 1.0, 0.0, 0.0]))
    assert_allclose(d, (x[:, :3] ** 2).sum(1), rtol=1e-12)


def test_mahalanobis_singular_cov_additional():
    rng = np.random.default_rng(10243)
    x = rng.standard_normal((40, 5))
    a = rng.standard_normal((5, 3))
    # Linear algebra for the pseudo-inverse of a rank-deficient covariance
    # is unreliable on WASM
    pinv = a @ np.linalg.inv(a.T @ a) @ np.linalg.inv(a.T @ a) @ a.T
    d = robcov.mahalanobis(x, cov=a @ a.T)
    assert_allclose(d, np.einsum("ij,jk,ik->i", x, pinv, x), rtol=1e-8)

    d_sqrt = robcov.mahalanobis(x, cov=a @ a.T, sqrt=True)
    assert_allclose(d_sqrt, np.sqrt(d), rtol=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_mahalanobis_numerically_singular_cov(seed):
    # GH-10247: A rank deficient covariance with rounding errors does not have
    # an exactly zero pivot in the LU factorization on some platforms (macOS,
    # WASM), where numpy.linalg.solve returns huge values without an error. The
    # rotation of the rank 3 covariance a a' by an orthogonal matrix has these
    # rounding errors on all platforms. The pseudo-inverse of b b' is
    # b (b'b)^(-2) b' if b has full column rank.
    rng = np.random.default_rng(10243 + seed)
    x = rng.standard_normal((40, 5))
    q, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    b = q @ rng.standard_normal((5, 3))
    cov = b @ b.T
    cov = (cov + cov.T) / 2
    pinv = b @ np.linalg.inv(b.T @ b) @ np.linalg.inv(b.T @ b) @ b.T
    d = robcov.mahalanobis(x, cov=cov)
    assert_allclose(d, np.einsum("ij,jk,ik->i", x, pinv, x), rtol=1e-8)
    assert np.all(d >= 0)


def test_mahalanobis_ill_conditioned_cov():
    # a covariance that is ill-conditioned but not singular to working precision
    # does not use the pseudo-inverse, the distance is the one of the inverse
    rng = np.random.default_rng(10243)
    x = rng.standard_normal((40, 5))
    q, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    evals = np.array([1.0, 1e-3, 1e-5, 1e-8, 1e-10])
    cov = (q * evals) @ q.T
    d = robcov.mahalanobis(x, cov=(cov + cov.T) / 2)
    assert_allclose(d, ((x @ q) ** 2 / evals).sum(1), rtol=1e-4)


@pytest.mark.parametrize("span", [1e8, 1e16, 1e24])
def test_mahalanobis_badly_scaled_cov(span):
    # The covariance of variables with a ratio of variances above 1e15 has a
    # numerical rank below its dimension but it is not singular, the
    # pseudo-inverse would drop the variables with a small variance.
    # The distance does not depend on the scales, z' corr^(-1) z.
    rng = np.random.default_rng(10243)
    corr = np.array(
        [
            [1.0, 0.5, 0.2, 0.1],
            [0.5, 1.0, 0.3, 0.2],
            [0.2, 0.3, 1.0, 0.4],
            [0.1, 0.2, 0.4, 1.0],
        ]
    )
    z = rng.standard_normal((50, 4)) @ np.linalg.cholesky(corr).T
    expected = np.einsum("ij,jk,ik->i", z, np.linalg.inv(corr), z)

    sd = np.geomspace(span**0.25, span**-0.25, 4)
    cov = sd[:, None] * corr * sd
    assert_allclose(robcov.mahalanobis(z * sd, cov=cov), expected, rtol=1e-8)


def test_mahalanobis_cov_not_square():
    # the error for a cov that is not square is not replaced by the fallback
    # for a singular matrix
    x = np.ones((10, 5))
    with pytest.raises(np.linalg.LinAlgError, match="square"):
        robcov.mahalanobis(x, cov=np.ones((5, 4)))


def test_cov_weighted_det_non_finite_determinant():
    # a determinant that overflows plain det is normalized via slogdet
    # (GH-10287): det(wcov) == 1 instead of a LinAlgError
    x = np.eye(6) * 1e30
    cov, _ = robcov.cov_weighted(
        x, np.ones(6), center=np.zeros(6), weights_cov_denom="det"
    )
    assert np.isfinite(cov).all()
    assert_allclose(np.linalg.det(cov), 1.0, rtol=1e-6)

    # a singular cross product has det == 0 and must raise as well
    x = np.diag([1.0, 0.0])
    with pytest.raises(np.linalg.LinAlgError, match="must be positive and finite"):
        robcov.cov_weighted(
            x, np.ones(2), center=np.zeros(2), weights_cov_denom="det"
        )

    # a finite determinant is normalized as before: for diag(2, 3) the
    # cross product is diag(4, 9) with det 36, so det ** (1 / 2) is 6
    x = np.diag([2.0, 3.0])
    cov, _ = robcov.cov_weighted(
        x, np.ones(2), center=np.zeros(2), weights_cov_denom="det"
    )
    assert_allclose(cov, np.diag([4 / 6, 9 / 6]), rtol=1e-15)


@pytest.mark.parametrize("weights_cov_denom", [None, 1, 7.5])
@pytest.mark.parametrize("given_center", [False, True])
def test_cov_weighted_weights_cov(weights_cov_denom, given_center):
    # wmean = sum(w_i x_i) / sum(w_i) unless center is given, and
    # wcov = sum(v_i (x_i - m) (x_i - m)') / denom with the weights v_i of the
    # covariance, denom = sum(v_i) - ddof by default, 1 for the cross product
    # and weights_cov_denom - ddof otherwise
    rng = np.random.default_rng(14142)
    x = rng.standard_normal((12, 3))
    w = rng.uniform(0.5, 2, size=12)
    v = rng.uniform(0.1, 1, size=12)
    ddof = 2
    center = np.array([0.1, -0.2, 0.3]) if given_center else None
    cov, mean = robcov.cov_weighted(
        x,
        w,
        center=center,
        weights_cov=v,
        weights_cov_denom=weights_cov_denom,
        ddof=ddof,
    )

    m = center if given_center else (w[:, None] * x).sum(0) / w.sum()
    xdm = x - m
    cross = np.einsum("i,ij,ik->jk", v, xdm, xdm)
    denom = {None: v.sum() - ddof, 1: 1.0, 7.5: 7.5 - ddof}[weights_cov_denom]
    assert_allclose(mean, m, rtol=1e-13)
    assert_allclose(cov, cross / denom, rtol=1e-13)


def test_covdetmcd_rank_by_logdet():
    # GH-10295: det(cov) overflows to inf for every starting set, so
    # np.argmin(det_all) silently picked the first start and the selected
    # start changed with the scale of the data.
    # The seed is chosen so that the best start is not the first one.
    rng = np.random.default_rng(11)
    x = rng.standard_normal((100, 30)) * 5e5
    h = 65

    res = robcov.CovDetMCD(x).fit(h, maxiter_step=2, reweight=False)
    res_scaled = robcov.CovDetMCD(x / 4.0).fit(h, maxiter_step=2, reweight=False)

    # the starts of the unscaled data overflow to inf for every determinant
    assert np.all(np.isinf(res.det_all))
    # determinants of the scaled data are finite
    assert np.all(np.isfinite(res_scaled.det_all))
    # the overflowing fit selects the same start as the old determinant
    # criterion evaluated on the finite, scaled determinants
    assert res.idx_best == np.argmin(res_scaled.det_all)
    # ranking by log-determinant is scale-equivariant ...
    assert res.idx_best == res_scaled.idx_best
    assert res.idx_best != 0
    # ... and exactly preserves a power-of-two rescaling
    assert_allclose(res.mean, 4.0 * res_scaled.mean)
    assert_allclose(res.cov, 16.0 * res_scaled.cov)


def test_covdetmm():

    # results from rrcov
    # CovMMest(x = hbk, eff.shape=FALSE,
    #          control=CovControlMMest(sest=CovControlSest(method="sdet")))
    cov_dmm_r = np.array(
        """
        1.72174266670826 0.06925842715939 0.20781848922667 0.10749343153015
        0.06925842715939 1.74566218886362 0.22161135221404 -0.00517023660647
        0.20781848922667 0.22161135221404 1.63937749762534 -0.17217102475913
        0.10749343153015 -0.00517023660647 -0.17217102475913 0.48174480967136
        """.split(),
        float,
    ).reshape(4, 4)

    mean_dmm_r = np.array(
        [1.5388643420460, 1.8027582110408, 1.6811517253521, -0.0755069488908]
    )

    # using same c as rrcov
    c = 5.81031555752526
    mod = robcov.CovDetMM(dta_hbk, norm=robnorms.TukeyBiweight(c=c))
    res = mod.fit()

    assert_allclose(res.mean, mean_dmm_r, rtol=1e-5)
    assert_allclose(res.cov, cov_dmm_r, rtol=1e-5, atol=1e-5)

    # using c from table,
    mod = robcov.CovDetMM(dta_hbk)
    res = mod.fit()

    assert_allclose(res.mean, mean_dmm_r, rtol=1e-3)
    assert_allclose(res.cov, cov_dmm_r, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("c_mean", [5.0, 8.0])
def test_covm_default_scale_bias(c_mean):
    # fit raised a TypeError with norm_mean and without scale_bias
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    norm_mean = robnorms.TukeyBiweight(c=c_mean)
    norm_scatter = robnorms.TukeyBiweight(c=5.0)
    kwds = {"norm_mean": norm_mean, "norm_scatter": norm_scatter}
    res = robcov.CovM(x, **kwds).fit()

    # closed form of the biweight, for the norm of the scale
    scale_bias = scale_bias_cov_biw(5.0, x.shape[1])[0]
    res2 = robcov.CovM(x, scale_bias=scale_bias, **kwds).fit()
    assert_allclose(res.scale, res2.scale, rtol=1e-8)
    assert_allclose(res.mean, res2.mean, rtol=1e-8)
    assert_allclose(res.cov, res2.cov, rtol=1e-8)


def test_covdetmm_options_s():
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    options_s = {"maxiter": 1, "maxiter_step": 1}
    mod = robcov.CovDetMM(x)
    res = mod.fit(options_s=options_s)

    # the two stages by hand
    res_s = robcov.CovDetS(x).fit(**options_s)
    res_mm = robcov.CovM(x, norm_mean=mod.norm).fit(
        start_mean=res_s.mean,
        start_shape=res_s.shape,
        start_scale=res_s.scale,
        update_scale=False,
    )
    assert_allclose(res.mean, res_mm.mean, rtol=1e-12)
    assert_allclose(res.cov, res_mm.cov, rtol=1e-12)
    assert_allclose(res.scale, res_s.scale, rtol=1e-12)
    # the options change the first stage
    assert not np.isclose(res.scale, mod.fit().scale, rtol=1e-3)

    with pytest.raises(TypeError, match="options_s"):
        mod.fit(options_s=[1])


@pytest.mark.parametrize("estimator", [robcov.CovM, robcov.CovDetS, robcov.CovDetMM])
def test_covm_mahalanobis_at_cov(estimator):
    # The distances in the results were computed with shape / scale instead
    # of the covariance shape * scale**2, so that they were too large by the
    # factor scale**1.5.
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    res = estimator(x).fit()
    assert_allclose(res.cov, res.shape * res.scale**2, rtol=1e-13)
    resid = x - res.mean
    d2 = np.einsum("ij,ij->i", resid, np.linalg.solve(res.cov, resid.T).T)
    assert_allclose(res.mahalanobis, np.sqrt(d2), rtol=1e-10)
    # observations 1 to 14 of the hbk data are the outliers in the
    # explanatory variables (Hawkins, Bradu and Kass 1984)
    cutoff = np.sqrt(stats.chi2.ppf(0.975, 3))
    assert_equal(np.flatnonzero(res.mahalanobis > cutoff), np.arange(14))


def test_covm_fit_start_values_array_like():
    # start values are converted, the second stage of an MM-estimator with
    # the scale fixed at the start
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    res_s = robcov.CovDetS(x).fit()
    mod = robcov.CovM(x)
    res = mod.fit(
        start_mean=res_s.mean,
        start_shape=res_s.shape,
        start_scale=res_s.scale,
        maxiter=5,
        update_scale=False,
    )
    res_list = mod.fit(
        start_mean=res_s.mean.tolist(),
        start_shape=res_s.shape.tolist(),
        start_scale=np.float32(res_s.scale),
        maxiter=5.0,
        update_scale=np.False_,
    )
    assert res.converged
    assert res_list.n_iter == res.n_iter
    assert_allclose(res.scale, res_s.scale, rtol=1e-15)
    assert_allclose(res_list.scale, res_s.scale, rtol=1e-6)
    assert_allclose(res_list.cov, res.cov, rtol=1e-5)
    assert_allclose(res_list.mean, res.mean, rtol=1e-5)


@pytest.mark.parametrize(
    "start_mean, full",
    [
        (1, [1.0, 1.0, 1.0]),
        (np.float64(1.5), [1.5, 1.5, 1.5]),
        ([[1.0, 2.0, 1.5]], [1.0, 2.0, 1.5]),
        (pd.DataFrame([[1.0, 2.0, 1.5]]), [1.0, 2.0, 1.5]),
    ],
)
def test_covm_fit_start_mean_broadcast_deprecated(start_mean, full):
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    mod = robcov.CovM(x)
    with pytest.warns(FutureWarning, match="start_mean with shape") as rec:
        res = mod.fit(start_mean=start_mean)
    assert rec[0].filename == __file__
    expected = mod.fit(start_mean=full)
    assert_allclose(res.mean, expected.mean, rtol=1e-13)
    assert_allclose(res.cov, expected.cov, rtol=1e-13)

    with pytest.warns(FutureWarning, match="start_mean with shape"):
        res0 = mod.fit(start_mean=start_mean, maxiter=0)
    assert_allclose(res0.mean, full, rtol=1e-15)


@pytest.mark.parametrize("start_mean", [0.3, np.array(0.3), [0.3], [[0.3]]])
def test_covm_fit_start_mean_one_variable(start_mean):
    # these are valid for one variable and do not warn
    x = dta_hbk[["X1"]].to_numpy()
    mod = robcov.CovM(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        res = mod.fit(start_mean=start_mean)
    assert_allclose(res.mean, mod.fit(start_mean=[0.3]).mean, rtol=1e-13)


@pytest.mark.parametrize(
    "kwds, error, match",
    [
        ({"start_mean": np.zeros(2)}, ValueError, "start_mean"),
        ({"start_mean": [1.5]}, ValueError, "start_mean"),
        ({"start_mean": "0"}, ValueError, "start_mean"),
        ({"start_mean": np.complex128(1 + 2j)}, ValueError, "start_mean"),
        ({"start_mean": np.array([[1 + 2j, 1, 1]])}, ValueError, "start_mean"),
        ({"start_mean": np.zeros((2, 3))}, ValueError, "start_mean"),
        ({"start_mean": np.nan}, ValueError, "start_mean"),
        ({"start_mean": np.inf}, ValueError, "start_mean"),
        ({"start_shape": np.eye(2)}, ValueError, "start_shape"),
        ({"start_scale": "1"}, TypeError, "start_scale"),
        ({"maxiter": 2.5}, TypeError, "maxiter"),
        # UnboundLocalError and TypeError before
        ({"maxiter": -1}, ValueError, "maxiter must be non-negative"),
        ({"update_scale": False}, ValueError, "start_scale is required"),
    ],
)
def test_covm_fit_invalid_start_values_raise(kwds, error, match):
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    with pytest.raises(error, match=match):
        robcov.CovM(x).fit(**kwds)


@pytest.mark.parametrize("factor", [0.01, 10.0, 1000.0])
def test_covm_default_start_scale_equivariant(factor):
    # The default start used the scale 1 with the shape of the sample
    # covariance, so all biweight weights were zero for data in large units
    # (here hbk times 10 and 1000) and the fit raised LinAlgError.
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    res = robcov.CovM(x).fit()
    res_f = robcov.CovM(factor * x).fit()
    assert res.converged
    assert res_f.converged
    assert_allclose(res_f.mean, factor * res.mean, rtol=1e-5)
    assert_allclose(res_f.cov, factor**2 * res.cov, rtol=1e-5)
    assert_allclose(res_f.scale, factor * res.scale, rtol=1e-5)
    assert_allclose(res_f.mahalanobis, res.mahalanobis, rtol=1e-5)
    # rrcov CovSest(x), as in test_cov_ms
    assert_allclose(
        res.mean, [1.53420879676, 1.82865741024, 1.65565146981], rtol=1e-5
    )


def test_covm_start_scale_without_start_shape():
    # A start_scale given without start_shape was replaced by the k-th root
    # of the determinant of the sample covariance. One step from the start:
    # the weighted mean with the biweight weights of the distances at the
    # sample covariance shape and the given scale.
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    mod = robcov.CovM(x)
    start_scale = 1.5
    res = mod.fit(start_scale=start_scale, maxiter=1, update_scale=False)

    cov = np.cov(x.T)
    shape = cov / np.linalg.det(cov) ** (1 / 3)
    med = np.median(x, axis=0)
    d = robcov.mahalanobis(x - med, shape, sqrt=True) / start_scale
    w = mod.norm_mean.weights(d)
    assert_allclose(res.mean, w @ x / w.sum(), rtol=1e-12)
    assert_allclose(res.scale, start_scale, rtol=1e-15)


def test_covm_maxiter_zero_returns_start():
    # maxiter=0 raised UnboundLocalError. It returns the starting values:
    # by default the median and the sample covariance.
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    res = robcov.CovM(x).fit(maxiter=0)
    med = np.median(x, axis=0)
    cov = np.cov(x.T)
    assert res.n_iter == 0
    assert not res.converged
    assert_allclose(res.mean, med, rtol=1e-15)
    assert_allclose(res.cov, cov, rtol=1e-12)
    assert_allclose(np.linalg.det(res.shape), 1, rtol=1e-12)
    d2 = np.sum((x - med) @ np.linalg.inv(cov) * (x - med), axis=1)
    assert_allclose(res.mahalanobis, np.sqrt(d2), rtol=1e-10)
    # given starting values, with the scale fixed
    shape = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 4 / 7]])
    res = robcov.CovM(x).fit(
        start_mean=[1.0, 2.0, 3.0],
        start_shape=shape,
        start_scale=1.5,
        maxiter=0,
        update_scale=False,
    )
    assert_allclose(res.mean, [1.0, 2.0, 3.0], rtol=1e-15)
    assert_allclose(res.cov, 2.25 * shape, rtol=1e-15)
    assert_allclose(res.scale, 1.5, rtol=1e-15)


@pytest.mark.parametrize("factor", [1.0, 1000.0])
def test_covm_start_shape_without_start_scale(factor):
    # With start_shape and without start_scale, the start used the scale 1,
    # so that all biweight weights were zero for hbk times 1000 and the fit
    # raised LinAlgError.
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    cov = np.cov(x.T)
    shape = cov / np.linalg.det(cov) ** (1 / 3)
    res = robcov.CovM(x).fit(start_shape=shape)
    res_f = robcov.CovM(factor * x).fit(start_shape=shape)
    assert res_f.converged
    # equivariant up to the convergence tolerance of the iterations
    assert_allclose(res_f.mean, factor * res.mean, rtol=1e-5)
    assert_allclose(res_f.scale, factor * res.scale, rtol=1e-5)
    assert_allclose(res_f.cov, factor**2 * res.cov, rtol=1e-5)
    # rrcov CovSest(x), as in test_cov_ms; the start only changes the
    # point where the iterations stop
    assert_allclose(
        res.mean, [1.53420879676, 1.82865741024, 1.65565146981], rtol=1e-5
    )
    # the starting scale makes the median of the squared Mahalanobis
    # distances at the median the median of the chi-square distribution
    res0 = robcov.CovM(factor * x).fit(start_shape=shape, maxiter=0)
    xc = factor * (x - np.median(x, axis=0))
    d2 = np.sum(xc @ np.linalg.inv(shape) * xc, axis=1)
    scale0 = np.sqrt(np.median(d2) / stats.chi2.ppf(0.5, 3))
    assert_allclose(res0.scale, scale0, rtol=1e-12)
    assert_allclose(np.median(res0.mahalanobis**2), stats.chi2.ppf(0.5, 3), rtol=1e-12)


def test_covdet_one_column():
    # GH-10300: np.cov returns a 0-d array for data with a single column,
    # so the covariance shape was wrong in CovDetMCD, CovDetS, CovDetMM
    # and in the no-start branch of CovM.
    rng = np.random.default_rng(3)
    x = rng.standard_normal((50, 1))
    h = 26

    for res in (
        robcov.CovDetMCD(x).fit(h),
        robcov.CovDetS(x).fit(),
        robcov.CovDetMM(x).fit(),
        robcov.CovM(x).fit(),
    ):
        cov = np.asarray(res.cov)
        assert cov.shape == (1, 1)
        assert np.all(np.isfinite(cov))
        assert cov[0, 0] > 0

    # Accuracy on a constructed dataset with an unambiguous optimum: a tight
    # core of h points plus 24 far outliers. The C-steps converge to the core
    # for any correct implementation, i.e. to the minimum-variance sliding
    # window of the sorted data, which is the exact univariate MCD solution.
    core = 10 + 0.01 * rng.standard_normal((h, 1))
    outliers = np.concatenate([np.full((12, 1), -100.0), np.full((12, 1), 100.0)])
    x2 = np.concatenate([core, outliers])
    raw = robcov.CovDetMCD(x2).fit(h).results_raw

    x2_sorted = np.sort(x2[:, 0])
    windows = np.lib.stride_tricks.sliding_window_view(x2_sorted, h)
    window_vars = windows.var(axis=1, ddof=1)
    idx_min = np.argmin(window_vars)
    assert_allclose(raw.det_subset, window_vars[idx_min], rtol=1e-12)
    fac = robcov.coef_normalize_cov_truncated(h / x2.shape[0], 1)
    assert_allclose(raw.cov, fac * window_vars[idx_min], rtol=1e-12)
    assert_allclose(raw.mean[0], x2_sorted[idx_min : idx_min + h].mean(), rtol=1e-12)


def test_cov_ogk_one_column():
    # np.cov returns a 0-d array for a single column, so that the reweighted
    # covariance of cov_ogk had shape ()
    rng = np.random.default_rng(3)
    x = 1 + 2 * rng.standard_normal((20000, 1))
    res = robcov.cov_ogk(x)
    assert res.cov.shape == (1, 1)
    assert res.cov_raw.shape == (1, 1)
    assert res.mean.shape == (1,)
    # both are consistent for the variance at the normal distribution
    assert_allclose(res.cov, [[4.0]], rtol=0.05)
    assert_allclose(res.cov_raw, [[4.0]], rtol=0.05)
    assert_allclose(res.mean, [1.0], atol=0.1)
    # the reweighted covariance is the variance of the kept observations,
    # rescaled for the truncation
    kept = x[res.mask]
    assert_allclose(res.cov, np.var(kept, ddof=1) * res.scale_factor, rtol=1e-12)
    # without reweighting the result is the raw estimate
    res0 = robcov.cov_ogk(x, reweight=None)
    assert res0.cov.shape == (1, 1)
    assert_allclose(res0.cov, res.cov_raw)


@pytest.mark.parametrize(
    "reweight, rescale_raw",
    [
        (None, True),
        (None, False),
        (False, True),
        (False, False),
        (0.9, True),
        (0.9, False),
    ],
)
def test_cov_ogk_closed_form_without_orthogonalization(reweight, rescale_raw):
    # With maxiter=0 there is no orthogonalization step. The raw estimate is
    # the coordinatewise median and the diagonal matrix of the squared MAD,
    # and the distances, the rescaling and the reweighting follow from it in
    # closed form. reweight=False is the same as reweight=None.
    rng = np.random.default_rng(16180)
    loadings = np.array([[1.0, 0, 0], [0.5, 1.0, 0], [0.2, 0.3, 2.0]])
    x = rng.standard_normal((60, 3)) @ loadings.T
    x[:4] += 6
    nobs, k_vars = x.shape
    res = robcov.cov_ogk(x, maxiter=0, reweight=reweight, rescale_raw=rescale_raw)

    med = np.median(x, axis=0)
    scale = robscale.mad(x)
    d = (((x - med) / scale) ** 2).sum(1)
    fac_raw = np.median(d) / stats.chi2.ppf(0.5, k_vars)
    cov_raw = np.diag(scale**2) * (fac_raw if rescale_raw else 1)
    assert_allclose(res.transf0, np.eye(k_vars), rtol=1e-15)
    assert_allclose(res.loc_raw, med, rtol=1e-13)
    assert_allclose(res.cov_raw, cov_raw, rtol=1e-13)
    assert res.method == "ogk"

    if reweight:
        # hard rejection at the chi2 quantile of the rescaled distances, and
        # the consistency factor of a truncated normal sample
        mask = d <= fac_raw * stats.chi2.ppf(reweight, k_vars)
        assert 0 < (~mask).sum() < nobs
        fac = reweight / stats.chi2.cdf(stats.chi2.ppf(reweight, k_vars), k_vars + 2)
        assert_equal(res.mask, mask)
        assert res.n_trunc == (~mask).sum()
        assert_allclose(res.mahalanobis_raw, d, rtol=1e-13)
        assert_allclose(res.scale_factor_raw, fac_raw, rtol=1e-13)
        assert_allclose(res.scale_factor, fac, rtol=1e-13)
        assert_allclose(res.mean, x[mask].mean(0), rtol=1e-13)
        assert_allclose(res.cov, fac * np.cov(x[mask].T), rtol=1e-13)
    else:
        assert res.mask is None
        assert res.n_trunc == 0
        assert res.scale_factor == 1
        assert_allclose(res.mean, med, rtol=1e-13)
        assert_allclose(res.cov, cov_raw, rtol=1e-13)
        if rescale_raw:
            assert_allclose(res.mahalanobis_raw, d, rtol=1e-13)
            assert_allclose(res.scale_factor_raw, fac_raw, rtol=1e-13)
        else:
            assert res.mahalanobis_raw is None
            assert res.scale_factor_raw == 1


def test_cov_tyler_regularized_one_column():
    # The plugin for the shrinkage factor is 0 / 0 for a single variable, and
    # the normalized scatter of a single variable is 1.
    rng = np.random.default_rng(3)
    x = rng.standard_normal((50, 1))
    res = robcov.cov_tyler_regularized(x)
    assert res.cov.shape == (1, 1)
    assert_allclose(res.cov, [[1.0]])
    assert res.shrinkage_factor == 0
    res = robcov.cov_tyler_regularized(x, shrinkage_factor=0.1)
    assert_allclose(res.cov, [[1.0]])
    assert res.shrinkage_factor == 0.1


def test_cov_iter_one_column():
    rng = np.random.default_rng(3)
    x = 1 + rng.standard_normal((50, 1))
    res = robcov._cov_iter(x, robcov.weights_quantile, weights_args=(0.5,))
    assert res.cov.shape == (1, 1)
    # the default starting value is the sample variance
    cov_init = np.var(x, ddof=1, axis=0)[None, :]
    res2 = robcov._cov_iter(
        x, robcov.weights_quantile, weights_args=(0.5,), cov_init=cov_init
    )
    assert_allclose(res.cov, res2.cov, rtol=1e-12)
    assert_allclose(res.mean, res2.mean, rtol=1e-12)


def test_covdetmcd_starting_iterations_converge(monkeypatch):
    # The iterations for the starting sets of CovDetMCD, CovDetS and CovDetMM
    # compared the covariance with the starting covariance instead of the
    # previous iterate, so that they never stopped before maxiter=100.
    calls = []
    cov_iter = robcov._cov_iter

    def recording_cov_iter(data, weights_func, **kwds):
        res = cov_iter(data, weights_func, **kwds)
        calls.append((data, weights_func, kwds["weights_args"], res))
        return res

    monkeypatch.setattr(robcov, "_cov_iter", recording_cov_iter)
    res = robcov.CovDetMCD(dta_hbk).fit(40, reweight=False)
    # the estimate does not change, rrcov CovMcd as in test_covdetmcd
    assert_allclose(res.mean, [1.7725, 2.2050, 1.5375, -0.0575], rtol=1e-5)

    assert len(calls) == 8
    for data, weights_func, weights_args, res_i in calls:
        assert res_i.converged
        assert res_i.n_iter < 100
        # the converged covariance (before rescaling) is a fixed point
        cov = res_i.cov / res_i.scale_factor
        w = weights_func(robcov.mahalanobis(data, cov=cov), *weights_args)
        assert_allclose(robcov.cov_weighted(data, w)[0], cov, rtol=1e-6)


def test_naive_ledoit_wolf_one_column():
    # the shrinkage target is the empirical covariance for a single variable,
    # the shrinkage intensity was 0 / 0
    rng = np.random.default_rng(3)
    x = rng.standard_normal((50, 1))
    res = robcov._naive_ledoit_wolf_shrinkage(x, 0)
    assert_allclose(res.cov, [[np.mean(x**2)]], rtol=1e-12)


@pytest.mark.parametrize("nobs", [50, 51])
def test_cov_starting_one_column(nobs):
    rng = np.random.default_rng(3)
    x = 1 + 2 * rng.standard_normal((nobs, 1))
    res = robcov._cov_starting(x)
    for r in res:
        cov = np.asarray(r.cov)
        assert cov.shape == (1, 1)
        assert np.all(np.isfinite(cov))
        assert cov[0, 0] > 0

    xs = x - np.median(x, axis=0)
    # the first start is the covariance of the observations below the first
    # percentile of the squared distances, rescaled for the truncation
    p = min(3 / nobs * 200, 100)
    d = xs[:, 0] ** 2
    xsp = xs[d < np.percentile(d, p)]
    expected = np.var(xsp, ddof=1) * robcov.coef_normalize_cov_truncated(p / 100, 1)
    assert res[0].method == "pearson truncated"
    assert_allclose(res[0].cov, [[expected]], rtol=1e-12)

    # correlation matrices of a single variable are 1, the spatial sign of a
    # single variable is the sign, which is 0 for the median if nobs is odd
    tanh, spatial, spearman, normal_scores = res[-4:]
    assert [r.method for r in res[-4:]] == [
        "tanh",
        "spatial",
        "spearman",
        "normal-scores",
    ]
    for r in (tanh, spearman, normal_scores):
        assert_allclose(r.cov, [[1.0]])
    assert_allclose(spatial.cov, [[np.var(np.sign(xs), ddof=1)]], rtol=1e-12)

    # standardized and retransformed results have the same shape
    for kwds in ({"standardize": True}, {"standardize": True, "retransform": True}):
        for r in robcov._cov_starting(x, **kwds):
            assert np.shape(getattr(r, "cov", r)) == (1, 1)


def test_det_root_does_not_overflow():
    # det(10 * I_400) = 10**400 overflows to inf; its 400th root is 10.
    assert_allclose(robcov._det_root(10 * np.eye(400)), 10.0, rtol=1e-12)
    a = np.random.default_rng(0).standard_normal((20, 5))
    cov = a.T @ a
    assert_allclose(robcov._det_root(cov), np.linalg.det(cov) ** (1 / 5), rtol=1e-12)
    # singular matrices keep det(cov) ** (1 / k), which is 0
    assert_equal(robcov._det_root(np.zeros((3, 3))), 0.0)


@pytest.mark.slow
@pytest.mark.parametrize("cov_class", [robcov.CovDetS, robcov.CovDetMM])
def test_covdet_large_k_det_normalization(cov_class):
    # GH-10257: normalizing to det(cov) = 1 overflowed for large k_vars and the
    # fit raised LinAlgError: Singular matrix.
    x = np.random.default_rng(0).standard_normal((400, 149))
    res = cov_class(x).fit()
    assert np.all(np.isfinite(res.cov))


@pytest.mark.parametrize("bp, c1", [(0.5, 1.547), (0.25, 2.937)])
def test_covdets_breakdown_point(bp, c1):
    # breakdown_point was ignored in CovDetS, and so in the first stage of
    # CovDetMM, the tuning parameter was always the one for 0.5.
    rng = np.random.default_rng(12345)
    x = rng.standard_normal((200, 3))
    x[:30] += 6

    # c1 is the biweight tuning parameter of a univariate S-estimator, i.e.
    # for k_vars=1 while the data used in the main fit below has 3 columns.
    # The values are to three decimals from tukeybiweight_bp in
    # statsmodels/robust/_tables.py.
    mod1 = robcov.CovDetS(x[:, :1], breakdown_point=bp)
    assert_allclose(mod1.norm.c, c1, atol=1e-3)

    mod = robcov.CovDetS(x, breakdown_point=bp)
    res = mod.fit()
    assert res.converged
    # An S-estimator solves mean(rho(d)) = breakdown_point * max(rho), and the
    # maximum of the biweight rho is c**2 / 6.
    d = robcov.mahalanobis(x - res.mean, res.cov, sqrt=True)
    assert_allclose(mod.norm.rho(d).mean() / (mod.norm.c**2 / 6), bp, rtol=1e-4)

    # the second stage of CovDetMM keeps the scale of the first stage
    res_mm = robcov.CovDetMM(x, breakdown_point=bp).fit()
    assert_allclose(res_mm.scale, res.scale, rtol=1e-12)


# Reference values from R package rrcov 1.7.7, with
# library(rrcov); rrcov:::.csolve.bw.S(bdp, p)$cc
# for p = 1, ..., 5, the keys are bdp.
tuning_s_rrcov = {
    0.5: [1.54764497988, 2.66080339285, 3.45288165132, 4.09656216395, 4.6520233426],
    0.25: [2.93701455396, 4.42744315897, 5.52807407121, 6.44260983164, 7.24226823826],
}


@pytest.mark.parametrize("bp", [0.5, 0.25])
@pytest.mark.parametrize("k_vars", [1, 2, 3, 4, 5])
def test_covdets_tuning_param_rrcov(bp, k_vars):
    x = np.random.default_rng(0).standard_normal((20, k_vars))
    c = tuning_s_rrcov[bp][k_vars - 1]
    assert_allclose(robcov.CovDetS(x, breakdown_point=bp).norm.c, c, rtol=1e-7)


def test_covdets_rrcov():
    # Compare with rrcov 1.7.7 CovSest, which is the DetS estimator of Hubert
    # et al. (2015). The data has 10 percent outliers. With a larger fraction
    # of outliers close to the breakdown point, the deterministic starts can
    # converge to a different local optimum than the random starts of R.
    # R code for the reference values, x is the data generated below:
    #   library(rrcov)
    #   fit <- CovSest(x, bdp=0.25, method="sdet")
    #   getCenter(fit); getCov(fit); fit@crit
    # location, covariance and scale for bdp=0.25 and for bdp=0.5
    rng = np.random.default_rng(20261024)
    x = rng.standard_normal((100, 3)) @ np.array(
        [[2.0, 0, 0], [-1.5, 1.2, 0], [0.5, 0.4, 1.0]]
    ).T
    x[:10] += 8

    mean = {
        0.25: [-0.00524687063576, 0.04258769820358, -0.13057640408221],
        0.5: [-0.161509713747, 0.146100688979, -0.165867731046],
    }
    cov = {
        0.25: [
            [6.83295247961, -4.60742865320, 2.07626921067],
            [-4.60742865320, 5.20520866750, -0.78744812934],
            [2.07626921067, -0.78744812934, 1.99580246834],
        ],
        0.5: [
            [4.333301973950, -2.971087338866, 1.342943692525],
            [-2.971087338866, 3.763362024027, -0.381964279551],
            [1.342943692525, -0.381964279551, 1.615986624137],
        ],
    }
    scale = {0.25: 1.60362742953, 0.5: 1.405747332}
    for bp in (0.25, 0.5):
        res = robcov.CovDetS(x, breakdown_point=bp).fit()
        assert_allclose(res.mean, mean[bp], rtol=1e-4, atol=1e-4)
        assert_allclose(res.cov, cov[bp], rtol=1e-4, atol=1e-4)
        assert_allclose(res.scale, scale[bp], rtol=1e-4)


@pytest.mark.parametrize("bp", [0.6, 1, 0, 0.0, -0.1, np.nan, np.inf])
@pytest.mark.parametrize("cov_class", [robcov.CovDetS, robcov.CovDetMM])
def test_covdet_breakdown_point_invalid(cov_class, bp):
    x = np.random.default_rng(0).standard_normal((30, 3))
    with pytest.raises(ValueError, match=r"breakdown_point must be in \(0, 0.5\]"):
        cov_class(x, breakdown_point=bp)


@pytest.mark.parametrize("cov_class", [robcov.CovDetS, robcov.CovDetMM])
def test_covdet_breakdown_point_none_deprecated(cov_class):
    x = np.random.default_rng(0).standard_normal((30, 3))
    with pytest.warns(FutureWarning, match="breakdown_point=None") as rec:
        mod = cov_class(x, breakdown_point=None)
    assert len(rec) == 1
    assert rec[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        res = mod.fit()
    expected = cov_class(x).fit()
    assert_allclose(res.mean, expected.mean, rtol=1e-13)
    assert_allclose(res.cov, expected.cov, rtol=1e-13)


def test_covdet_breakdown_point_not_float():
    x = np.random.default_rng(0).standard_normal((30, 3))
    with pytest.raises(TypeError, match="breakdown_point"):
        robcov.CovDetS(x, breakdown_point="0.25")


@pytest.mark.parametrize("cov_class", [robcov.CovDetS, robcov.CovDetMM])
def test_covdet_breakdown_point_small_high_dim(cov_class):
    # The default limits of the root finding in tuning_s_cov have no solution
    # for a small breakdown point and 20 variables, c is above 30.
    # The fit is not called because it is slow with 20 variables.
    x = np.random.default_rng(0).standard_normal((100, 20))
    mod = cov_class(x, breakdown_point=0.05)
    if cov_class is robcov.CovDetS:
        # R: rrcov:::.csolve.bw.S(0.05, 20)$cc
        assert_allclose(mod.norm.c, 34.3181640288, rtol=1e-8)


def test_covdet_breakdown_point_no_solution(monkeypatch):
    def raise_no_root(*args, **kwds):
        raise ValueError("f(a) and f(b) must have different signs")

    monkeypatch.setattr(robcov.rtools, "tuning_s_cov", raise_no_root)
    x = np.random.default_rng(0).standard_normal((30, 3))
    msg = r"breakdown_point=0.25 and k_vars=3"
    with pytest.raises(ValueError, match=msg):
        robcov.CovDetS(x, breakdown_point=0.25)


@pytest.mark.parametrize("shrinkage_factor", [False, True, np.False_])
def test_cov_tyler_regularized_bool_shrinkage_deprecated(shrinkage_factor):
    x = dta_hbk[["X1", "X2", "X3"]].to_numpy()
    with pytest.warns(FutureWarning, match="shrinkage_factor of type bool") as rec:
        res = robcov.cov_tyler_regularized(x, shrinkage_factor=shrinkage_factor)
    assert rec[0].filename == __file__
    expected = robcov.cov_tyler_regularized(
        x, shrinkage_factor=float(shrinkage_factor)
    )
    assert_allclose(res.cov, expected.cov, rtol=1e-13)
    assert res.n_iter == expected.n_iter


def test_cov_tyler_regularized_n_iter():
    # GH: n_iter was accumulated as `n_iter += i` inside `for i in
    # range(maxiter)`, giving a triangular-number count instead of the
    # actual number of completed iterations.
    rs = np.random.RandomState(0)
    x = rs.standard_normal((50, 3))
    res = robcov.cov_tyler_regularized(x, shrinkage_factor=0.1, maxiter=4, eps=0)
    assert res.n_iter == 4


def test_cov_tyler_regularized_corr_uses_scale():
    # GH: `corr * np.outer(scale_mad, scale_mad)` discarded its result
    # instead of `corr *= ...`, so the plugin-shrinkage `corr` matrix never
    # reflected the per-column MAD scale, only the (scale-free) correlation
    # structure from the std-standardized data.
    rs = np.random.RandomState(0)
    nobs = 1000
    x = rs.standard_normal((nobs, 2))
    x[:, 0] *= 100  # column 0 has a much larger scale than column 1

    res = robcov.cov_tyler_regularized(x, shrinkage_factor=None)
    ratio = res.corr[0, 0] / res.corr[1, 1]
    assert ratio > 100


def test_cov_tyler_regularized_start_cov():
    # The regularized estimate is the unique fixed point of the shrinkage
    # iteration (Chen, Wiesel and Hero 2011), so it does not depend on the
    # starting matrix.
    x = _tyler_data(2718, nobs=40)
    nobs, k_vars = x.shape
    sf = 0.2
    res = robcov.cov_tyler_regularized(x, shrinkage_factor=sf)
    res_eye = robcov.cov_tyler_regularized(
        x, start_cov=np.eye(k_vars), shrinkage_factor=sf
    )
    assert res.n_iter < 100
    assert res_eye.n_iter < 100
    assert res_eye.corr is None
    assert res_eye.shrinkage_factor == sf
    assert_allclose(res_eye.cov, res.cov, rtol=1e-10)

    # fixed point: c = (1 - sf) c0 + sf I, rescaled to trace k, with
    # c0 = (k / n) sum x_i x_i' / (x_i' c^-1 x_i)
    d = np.einsum("ij,jk,ik->i", x, np.linalg.inv(res.cov), x)
    c = (1 - sf) * k_vars / nobs * (x.T / d) @ x + sf * np.eye(k_vars)
    assert_allclose(res.cov, c * k_vars / np.trace(c), rtol=1e-10)


@pytest.mark.parametrize("normalize", [True, False, "trace"])
def test_cov_tyler_regularized_normalize_deprecated(normalize):
    # normalize was never used, the estimate always has trace k_vars
    x = _tyler_data(2720, nobs=40)
    k_vars = x.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = robcov.cov_tyler_regularized(x, shrinkage_factor=0.2)
    msg = "normalize has no effect"
    with pytest.warns(FutureWarning, match=msg) as record:
        res_n = robcov.cov_tyler_regularized(
            x, normalize=normalize, shrinkage_factor=0.2
        )
    assert len(record) == 1
    assert "after statsmodels 0.18 is released" in str(record[0].message)
    # the warning points at the caller
    assert record[0].filename == __file__
    assert res_n.n_iter == res.n_iter
    assert_allclose(np.trace(res_n.cov), k_vars, rtol=1e-12)
    assert_allclose(res_n.cov, res.cov, rtol=1e-12)


def test_cov_tyler_regularized_array_like():
    x = _tyler_data(2721, nobs=40)
    k_vars = x.shape[1]
    res = robcov.cov_tyler_regularized(
        x, start_cov=np.eye(k_vars), shrinkage_factor=0.2, maxiter=3, eps=0
    )
    res_conv = robcov.cov_tyler_regularized(
        pd.DataFrame(x),
        start_cov=np.eye(k_vars).tolist(),
        shrinkage_factor=0.2,
        maxiter=3.0,
        eps=0,
    )
    assert res_conv.n_iter == 3
    assert res_conv.shrinkage_factor == 0.2
    assert_allclose(res_conv.cov, res.cov, rtol=1e-13)


@pytest.mark.parametrize(
    "kwds, error, match",
    [
        ({"data": np.ones(10)}, ValueError, "data must have 2 dimensions"),
        ({"start_cov": np.eye(2)}, ValueError, "start_cov"),
        ({"shrinkage_factor": "0.1"}, TypeError, "shrinkage_factor"),
        ({"maxiter": 2.5}, TypeError, "maxiter"),
        ({"eps": "1e-10"}, TypeError, "eps"),
    ],
    ids=["1d-data", "start_cov", "shrinkage_factor", "maxiter", "eps"],
)
def test_cov_tyler_regularized_invalid_arguments_raise(kwds, error, match):
    kwds = {"data": _tyler_data(2722, nobs=40), **kwds}
    with pytest.raises(error, match=match):
        robcov.cov_tyler_regularized(**kwds)


@pytest.mark.parametrize("shrinkage_factor", [0.0, 0.2])
def test_cov_tyler_pairs_regularized_identical_pairs(shrinkage_factor):
    # With the pairs (x_i, x_i), every step of the pairwise iteration is the
    # step of cov_tyler_regularized.
    x = _tyler_data(2719, nobs=40)
    nobs, k_vars = x.shape
    kwds = {
        "start_cov": np.diag(robscale.mad(x, center=0) ** 2),
        "shrinkage_factor": shrinkage_factor,
        "maxiter": 3,
        "eps": 0,
    }
    res = robcov.cov_tyler_regularized(x, **kwds)
    pairs = [(xi, xi) for xi in x]
    msg = "cov_tyler_pairs_regularized is deprecated"
    with pytest.warns(FutureWarning, match=msg) as record:
        res_p = robcov.cov_tyler_pairs_regularized(
            pairs, nobs=nobs, k_vars=k_vars, **kwds
        )
    assert len(record) == 1
    assert "after statsmodels 0.18 is released" in str(record[0].message)
    # the warning points at the caller
    assert record[0].filename == __file__
    assert res.n_iter == 3
    assert res_p.n_iter == 3
    assert res_p.corr is None
    assert res_p.shrinkage_factor == shrinkage_factor
    assert_allclose(res_p.cov, res.cov, rtol=1e-12)


def test_robcov_SMOKE():
    # currently only smoke test or very loose comparisons to dgp
    nobs, k_vars = 100, 3

    mean = np.zeros(k_vars)
    cov = linalg.toeplitz(1.0 / np.arange(1, k_vars + 1))

    rs = np.random.RandomState(187649)
    x = rs.multivariate_normal(mean, cov, size=nobs)
    n_outliers = 1
    x[0, :2] = 50

    # xtx = x.T.dot(x)
    # cov_emp = np.cov(x.T)
    cov_clean = np.cov(x[n_outliers:].T)

    # GK, OGK
    robcov.cov_gk1(x[:, 0], x[:, 2])
    robcov.cov_gk(x)
    robcov.cov_ogk(x)

    # Tyler
    robcov.cov_tyler(x)
    robcov.cov_tyler_regularized(x, shrinkage_factor=0.1)

    x2 = np.array([x, x])
    x2_ = np.rollaxis(x2, 1)
    with pytest.warns(FutureWarning, match="cov_tyler_pairs_regularized"):
        robcov.cov_tyler_pairs_regularized(
            x2_,
            start_cov=np.diag(robust.mad(x) ** 2),
            shrinkage_factor=0.1,
            nobs=x.shape[0],
            k_vars=x.shape[1],
        )

    # others, M-, ...

    # estimation for multivariate t
    with pytest.warns(FutureWarning, match="weights_mvt is deprecated"):
        r = robcov._cov_iter(x, robcov.weights_mvt, weights_args=(3, k_vars))
    # rough comparison with DGP cov
    assert_allclose(r.cov, cov, rtol=0.5)

    # trimmed sample covariance
    r = robcov._cov_iter(
        x, robcov.weights_quantile, weights_args=(0.50,), rescale="med"
    )
    # rough comparison with DGP cov
    assert_allclose(r.cov, cov, rtol=0.5)

    # We use 0.75 quantile for truncation to get better efficiency
    # at q=0.5, cov is pretty noisy at nobs=100 and passes at rtol=1
    res_li = robcov._cov_starting(x, standardize=True, quantile=0.75)
    for _, res in enumerate(res_li):
        # note: basic cov are not properly scaled
        # check only those with _cov_iter rescaling, `n_iter`
        # include also ogk
        # need more generic detection of appropriate cov
        if hasattr(res, "n_iter") or hasattr(res, "cov_ogk_raw"):
            # inconsistent returns, redundant for now b/c no arrays
            c = getattr(res, "cov", res)
            # rough comparison with DGP cov
            assert_allclose(c, cov, rtol=0.5)
            # check average scaling
            assert_allclose(np.diag(c).sum(), np.diag(cov).sum(), rtol=0.25)
            c1, m1 = robcov._reweight(x, res.mean, res.cov)
            assert_allclose(c1, cov, rtol=0.4)
            assert_allclose(c1, cov_clean, rtol=1e-8)  # oracle, w/o outliers
            assert_allclose(m1, mean, rtol=0.5, atol=0.2)


def test_weights_mvt_deprecated():
    distance = np.array([0.0, 0.5, 2.0, 10.0])
    with pytest.warns(FutureWarning, match="weights_mvt is deprecated") as record:
        w = robcov.weights_mvt(distance, 3, 2)
    assert len(record) == 1
    assert "after statsmodels 0.18 is released" in str(record[0].message)
    # the warning points at the caller
    assert record[0].filename == __file__
    # weights of the multivariate t with 3 degrees of freedom in 2 variables
    assert_allclose(w, [5 / 3, 5 / 3.5, 1, 5 / 13], rtol=1e-13)


def test_weights_quantile():
    distance = np.array([3.0, 0.5, 7.0, 1.0, 9.0, 2.0])
    # the median of distance is 2.5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w = robcov.weights_quantile(distance)
        w_list = robcov.weights_quantile(distance.tolist(), frac=0.5)
        w_series = robcov.weights_quantile(pd.Series(distance), frac=0.5)
    assert_equal(w, [0, 1, 0, 1, 0, 1])
    assert_equal(w_list, w)
    # the weights are an ndarray for any array_like distance
    assert isinstance(w_series, np.ndarray)
    assert_equal(w_series, w)
    # the 0.8 quantile is 7.0, the indicator is strict
    assert_equal(robcov.weights_quantile(distance, frac=0.8), [1, 1, 0, 1, 0, 1])
    with pytest.raises(TypeError, match="frac"):
        robcov.weights_quantile(distance, frac="0.5")


@pytest.mark.parametrize("rescale", [True, False])
def test_weights_quantile_rescale_deprecated(rescale):
    distance = np.array([3.0, 0.5, 7.0, 1.0, 9.0, 2.0])
    with pytest.warns(FutureWarning, match="rescale has no effect") as record:
        w = robcov.weights_quantile(distance, 0.5, rescale=rescale)
    assert len(record) == 1
    assert "after statsmodels 0.18 is released" in str(record[0].message)
    # the warning points at the caller
    assert record[0].filename == __file__
    assert_equal(w, robcov.weights_quantile(distance, 0.5))


def test_cov_iter_invalid_rescale_raises():
    rs = np.random.RandomState(28345)
    x = rs.standard_normal((50, 3))
    with pytest.raises(ValueError, match="rescale"):
        robcov._cov_iter(
            x, robcov.weights_quantile, weights_args=(0.50,), rescale="not-a-rescale"
        )


def test_get_detcov_startidx_invalid_methods_cov_raises():
    rs = np.random.RandomState(28346)
    z = rs.standard_normal((50, 3))
    with pytest.raises(ValueError, match="methods_cov"):
        robcov._get_detcov_startidx(z, 30, methods_cov="not-all")


def _detmcd_data():
    # deterministic data without random numbers, 5 outliers in 40 observations
    n = 40
    i = np.arange(1, n + 1)
    x1 = np.sin(i) + 0.5 * np.cos(3 * i)
    x2 = np.cos(2 * i) + 0.3 * np.sin(5 * i)
    x3 = np.sin(3 * i + 1) + 0.2 * i / n
    x4 = np.cos(i / 2) + 0.4 * np.sin(7 * i)
    x2 = x2 + 0.6 * x1
    x3 = x3 + 0.4 * x1 - 0.3 * x2
    x = np.column_stack([x1, x2, x3, x4])
    x[[2, 10, 18, 26, 34]] += np.array([4, -3, 3.5, -4])
    return x


def test_get_detcov_startidx_r_deterministic_mcd():
    # The starting sets of the deterministic MCD of Hubert, Rousseeuw and
    # Verdonck (2012) for the tanh and the Spearman starting correlation, 1-based
    # indices from the function initset in r6pack of R robustbase 0.99.7 (the
    # h observations with the smallest distance after the orthogonalization,
    # standardization with median and Qn without the finite sample correction):
    #
    # z <- sweep(x, 2, apply(x, 2, median))
    # z <- sweep(z, 2, apply(z, 2, function(v) Qn(v, finite.corr = FALSE)), "/")
    # P <- eigen(cor(tanh(z)), symmetric = TRUE)$vectors   # or cor(z, method="spearman")
    # initset(z, scalefn, P, h)
    #
    # The distance used the wrong arguments of mahalanobis, mean was passed as
    # cov and cov as cov_inv.
    r_sets = {
        "tanh": [4, 6, 7, 8, 9, 10, 12, 15, 16, 20, 21, 22, 23, 25, 26, 28, 29, 31,
                 32, 33, 34, 40],
        "spearman": [4, 6, 7, 8, 9, 10, 12, 14, 15, 16, 20, 21, 22, 23, 25, 26, 28,
                     29, 31, 32, 33, 34],
    }
    x = _detmcd_data()
    starts = robcov._get_detcov_startidx(
        x, 22, options_start={"loc_func": robcov.median, "scale_func": robscale.qn_scale}
    )
    methods = [method for _, method in starts]
    for method, expected in r_sets.items():
        idx = starts[methods.index(method)][0]
        assert_equal(np.sort(idx) + 1, expected)


def test_get_detcov_startidx_ranks_by_mahalanobis_distance():
    # every starting set contains the h observations with the smallest squared
    # distance (z - mean)' cov^{-1} (z - mean) of its orthogonalized estimate
    x = _detmcd_data()
    h = 22
    z = (x - robcov.median(x)) / robcov.mad(x)
    starts = robcov._get_detcov_startidx(x, h)
    covs = robcov._cov_starting(z, standardize=False, quantile=0.5)
    covs = [c for c in covs if hasattr(c, "method")]
    assert len(starts) == len(covs)
    for (idx, method), c in zip(starts, covs, strict=True):
        assert method == c.method
        mean, cov = robcov._orthogonalize_det(z, c.cov, robcov.median, robcov.mad)
        resid = z - mean
        d = np.einsum("ij,ij->i", resid, np.linalg.solve(cov, resid.T).T)
        assert_equal(np.sort(idx), np.sort(np.argsort(d)[:h]))


@pytest.mark.parametrize(
    "cov_class, fit_kw",
    [
        (robcov.CovDetMCD, {"h": 51}),
        (robcov.CovDetS, {}),
        (robcov.CovDetMM, {}),
    ],
)
def test_covdet_zero_standardizing_scale_raises(cov_class, fit_kw):
    # GH-10437 suggestion 1: a binary column with more than half zeros has
    # MAD == 0; raise a clear ValueError instead of LinAlgError / empty fit.
    rng = np.random.default_rng(0)
    x = rng.standard_normal((100, 3))
    x[:, 2] = (rng.random(100) < 0.3).astype(float)
    assert (x[:, 2] == 0).sum() > 50
    assert_allclose(robcov.mad(x)[2], 0.0)

    with pytest.raises(ValueError, match="standardizing scale is zero"):
        cov_class(x).fit(**fit_kw)


def test_cov_starting_zero_mad_raises():
    # GH-10437: _cov_starting(standardize=True) also divides by mad0
    rng = np.random.default_rng(0)
    x = rng.standard_normal((100, 3))
    x[:, 2] = (rng.random(100) < 0.3).astype(float)
    with pytest.raises(ValueError, match="standardizing scale is zero"):
        robcov._cov_starting(x, standardize=True)


@pytest.mark.parametrize("reweight", [True, False])
def test_covdet_mcd_tilted_plane_exact_fit_raises(reweight):
    # https://github.com/statsmodels/statsmodels/issues/10437 (suggestion 2):
    # more than h observations on a tilted plane
    # (no column has MAD == 0). Put ALL rows on the plane so every C-step
    # subset is singular and CI is not sensitive to platform FP around a
    # near-exact-fit residual (Pyodide). Raise before reweight so default
    # reweight=True cannot hide the exact-fit case.
    rng = np.random.default_rng(0)
    x = rng.standard_normal((100, 3))
    x[:, 2] = x[:, 0] + x[:, 1]
    assert (robcov.mad(x) > 0).all()

    msg = "covariance of the h-subset is singular: at least h .* hyperplane"
    with pytest.raises(ValueError, match=msg):
        robcov.CovDetMCD(x).fit(h=51, reweight=reweight)


@pytest.mark.parametrize("m_on", [55, 60, 70, 80])
@pytest.mark.parametrize("seed", range(3))
def test_covdet_mcd_partial_tilted_plane_exact_fit_raises(m_on, seed):
    # At least h observations lie on a tilted plane, but not every row does.
    # R reference (robustbase 0.99.7): with x the matrix generated below,
    # covMcd(x, alpha=0.5, nsamp="deterministic") stops with the error
    # "More than h of the observations lie on a hyperplane." for all cases
    # (h = 52 is the R default for n=100, p=3).
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((100, 3))
    x[:m_on, 2] = x[:m_on, 0] + x[:m_on, 1]

    with pytest.raises(ValueError, match="lie on a hyperplane"):
        robcov.CovDetMCD(x).fit(h=52)


@pytest.mark.parametrize("m_on, raises", [(50, False), (51, True), (52, True)])
def test_covdet_mcd_exact_fit_boundary(m_on, raises):
    # The guard triggers if at least h observations lie on the plane, so h - 1
    # observations on the plane still fit.
    rng = np.random.default_rng(0)
    x = rng.standard_normal((100, 3))
    x[:m_on, 2] = x[:m_on, 0] + x[:m_on, 1]

    mod = robcov.CovDetMCD(x)
    if raises:
        with pytest.raises(ValueError, match="lie on a hyperplane"):
            mod.fit(h=51, reweight=False)
    else:
        res = mod.fit(h=51, reweight=False)
        assert not robcov._is_singular(res.cov)


@pytest.mark.parametrize("h", [1, 2, 3])
def test_covdet_mcd_h_too_small_raises(h):
    # h must be larger than the number of variables, here k_vars = 3
    rng = np.random.default_rng(0)
    x = rng.standard_normal((100, 3))

    msg = "h must be larger than the number of variables"
    with pytest.raises(ValueError, match=msg):
        robcov.CovDetMCD(x).fit(h=h)


def test_covdet_mcd_h_minimum_is_k_vars_plus_one():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((100, 3))
    res = robcov.CovDetMCD(x).fit(h=4, reweight=False)
    assert res.cov.shape == (3, 3)


def test_covdet_mcd_full_rank_polynomial_data_still_fits():
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 1, 200)
    x = np.column_stack([t**j for j in range(1, 6)])
    assert np.linalg.matrix_rank(x) == 5

    res = robcov.CovDetMCD(x).fit(h=(len(x) + x.shape[1] + 1) // 2)
    assert np.isfinite(np.linalg.det(res.cov))


def test_covdet_mcd_healthy_data_still_fits():
    # Sanity: ordinary full-rank Gaussian data still returns a non-singular
    # covariance after the exact-fit guard.
    rng = np.random.default_rng(1)
    x = rng.standard_normal((100, 3))
    res = robcov.CovDetMCD(x).fit(h=51)
    assert np.isfinite(np.linalg.det(res.cov))
    assert np.linalg.det(res.cov) > 0
    assert not robcov._is_singular(res.cov)


def _cov_ogk_cov(data):
    return robcov.cov_ogk(data).cov


@pytest.mark.parametrize("func", [robcov.cov_gk, _cov_ogk_cov])
@pytest.mark.parametrize("convert", [lambda x: x.tolist(), pd.DataFrame])
def test_cov_gk_ogk_array_like(func, convert):
    rng = np.random.default_rng(31415)
    x = rng.standard_normal((40, 3))
    x[:, 1] += x[:, 0]
    assert_allclose(func(convert(x)), func(x), rtol=1e-13)


def test_cov_gk_closed_form():
    # GK: (scale(x + y)**2 - scale(x - y)**2) / 4 off the diagonal and
    # scale(x)**2 on it
    rng = np.random.default_rng(27182)
    x = rng.standard_normal((40, 2))
    x[:, 1] += x[:, 0]
    mad = robscale.mad
    s_sum, s_diff = mad(x[:, 0] + x[:, 1]), mad(x[:, 0] - x[:, 1])
    off = (s_sum**2 - s_diff**2) / 4
    expected = np.array([[mad(x[:, 0]) ** 2, off], [off, mad(x[:, 1]) ** 2]])
    assert_allclose(robcov.cov_gk(x.tolist()), expected, rtol=1e-13)


@pytest.mark.parametrize("func", [robcov.cov_gk, robcov.cov_ogk])
@pytest.mark.parametrize(
    "data", [np.arange(10.0), np.ones((10, 2, 2)), 1.0], ids=["1d", "3d", "scalar"]
)
def test_cov_gk_ogk_rejects_non_2d(func, data):
    with pytest.raises(ValueError, match="data must have"):
        func(data)


@pytest.mark.parametrize("alpha", [0.5, 0.6, 0.9])
def test_covdetmcd_covmcd(alpha):
    # robustbase covMcd without small sample correction, h is 40, 47 and 68
    raw_r = results_r[f"mcd_{alpha}"]
    mod = robcov.CovDetMCD(dta_hbk)
    h = int(raw_r["h"])
    res = mod.fit(h)
    assert_allclose(res.results_raw.mean, raw_r["raw_center"], rtol=1e-10)
    assert_allclose(res.results_raw.cov.ravel(), raw_r["raw_cov"], rtol=1e-10)
    if alpha < 0.9:
        # Both keep the same 59 and 60 observations in the reweighting step
        assert_allclose(res.mean, raw_r["center"], rtol=1e-10)
        assert_allclose(res.cov.ravel(), raw_r["cov"], rtol=1e-10)

    # The cutoff for the squared distances d is chi2.ppf(trim_frac) in covMcd
    # and median(d) * chi2.ppf(trim_frac) / chi2.ppf(0.5) in CovDetMCD, which
    # was given to covMcd as wgtFUN. For h = 68 the cutoffs keep 71 and 70.
    for trim_frac in [0.9, 0.975, 0.99]:
        expected = results_r[f"mcd_median_{alpha}_{trim_frac}"]
        res = mod.fit(h, trim_frac=trim_frac)
        assert_allclose(res.mean, expected["center"], rtol=1e-10)
        assert_allclose(res.cov.ravel(), expected["cov"], rtol=1e-10)
