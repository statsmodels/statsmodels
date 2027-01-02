import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import linalg

from statsmodels.stats.covariance import (
    TransformCorrNormalResult,
    corr_normal_scores,
    corr_quadrant,
    corr_rank,
    transform_corr_normal,
)

from .results.results_covariance_tools import data as data_cov, results_r

VARIABLES = ["y1", "y2", "y3", "x1", "x2"]


@pytest.mark.parametrize("method", ["kendall", "quadrant", "spearman"])
def test_transform_corr_normal_list(method):
    # corr is array_like, but a list raised a TypeError for the methods that
    # transform it. Closed forms: sin(pi / 2 * r) for Kendall's tau and the
    # quadrant correlation, 2 * sin(pi / 6 * r) for Spearman's rho.
    corr = [0.1, 0.2, 0.5]
    if method == "spearman":
        expected = 2 * np.sin(np.pi / 6 * np.array(corr))
    else:
        expected = np.sin(np.pi / 2 * np.array(corr))
    res = transform_corr_normal(corr, method, return_var=True)
    assert isinstance(res.corr, np.ndarray)
    assert_allclose(res.corr, expected, rtol=1e-13)
    res_arr = transform_corr_normal(np.array(corr), method, return_var=True)
    assert_allclose(res.var, res_arr.var, rtol=1e-13)
    assert_allclose(transform_corr_normal(tuple(corr), method), expected, rtol=1e-13)
    # a Series is returned as a Series, as before
    res = transform_corr_normal(pd.Series(corr), method)
    assert isinstance(res, pd.Series)
    assert_allclose(res.to_numpy(), expected, rtol=1e-13)


@pytest.mark.parametrize(
    "method, expected",
    [
        ("pearson", [0.92, 0.13]),
        ("gauss_rank", [0.92, 0.13]),
        ("spearman", [1.02, 0.16]),
        ("kendall", [1.01, 0.15]),
        ("kendal", [1.01, 0.15]),  # accepted for "kendall"
        ("quadrant", [None, 0.58]),
    ],
)
def test_transform_corr_normal_var_published(method, expected):
    # Asymptotic variances at a normal distribution with correlation 0.2 and
    # 0.8. Footnote of Table 1 of Boudt, Cornelissen and Croux (2012), and
    # Croux and Dehon (2010) for the quadrant correlation. The input is the
    # population value of each correlation measure at that distribution.
    rho = np.array([0.2, 0.8])
    if method in ("pearson", "gauss_rank"):
        corr = rho
    elif method == "spearman":
        corr = 6 / np.pi * np.arcsin(rho / 2)
    else:
        corr = 2 / np.pi * np.arcsin(rho)
    res = transform_corr_normal(corr, method, return_var=True)
    assert_allclose(res.corr, rho, rtol=1e-12)
    for var, value in zip(res.var, expected, strict=True):
        if value is not None:
            # atol: the published values are rounded to 2 decimals
            assert_allclose(var, value, rtol=0, atol=0.0051)


@pytest.mark.parametrize(
    "method", ["pearson", "gauss_rank", "kendall", "Kendal", "quadrant", "spearman"]
)
def test_transform_corr_normal_population_values(method):
    # At the bivariate normal with correlation rho, Kendall's tau and the
    # quadrant correlation are 2 / pi * arcsin(rho), and Spearman's rho is
    # 6 / pi * arcsin(rho / 2) (Croux and Dehon 2010). The transformation
    # maps these population values back to rho.
    rho = np.array([-0.6, 0.0, 0.3, 0.9])
    if method in ("pearson", "gauss_rank"):
        corr = rho
    elif method == "spearman":
        corr = 6 / np.pi * np.arcsin(rho / 2)
    else:
        corr = 2 / np.pi * np.arcsin(rho)

    res = transform_corr_normal(corr, method)
    assert isinstance(res, np.ndarray)
    assert_allclose(res, rho, rtol=1e-12, atol=1e-15)  # atol for rho = 0

    res = transform_corr_normal(corr, method, result_object=True)
    assert isinstance(res, TransformCorrNormalResult)
    assert res.var is None
    assert_allclose(res.corr, rho, rtol=1e-12, atol=1e-15)


def test_transform_corr_normal_invalid_method():
    with pytest.raises(ValueError, match="method not recognized"):
        transform_corr_normal(np.array([0.5]), "pearsonr")


@pytest.mark.parametrize(
    "method, return_var",
    [("pearson", True), ("spearman", False), ("kendall", False), ("quadrant", True)],
)
def test_transform_corr_normal_not_a_correlation(method, return_var):
    # e.g. a covariance matrix gave a meaningless matrix
    cov = np.array([[4.0, 1.5], [1.5, 9.0]])
    with pytest.raises(ValueError, match="corr must be between -1 and 1"):
        transform_corr_normal(cov, method, return_var=return_var)


def test_transform_corr_normal_rounding_above_one():
    corr = np.array([[1.0, 0.5], [0.5, 1.0]]) * (1 + 1e-15)
    res = transform_corr_normal(corr, "spearman", return_var=True)
    assert_allclose(np.diag(res.corr), 1, rtol=1e-12)


def test_corr_qu_ns_REGRESSION():
    # regression tests, numbers from results
    nobs, k_vars = 100, 3
    mean = np.zeros(k_vars)
    cov = linalg.toeplitz(1.0 / np.arange(1, k_vars + 1))

    rs = np.random.RandomState(187649)
    x = rs.multivariate_normal(mean, cov, size=nobs)
    x = np.round(x, 3)

    res_cns = np.array(
        [
            [1.0, 0.39765225, 0.27222425],
            [0.39765225, 1.0, 0.38073085],
            [0.27222425, 0.38073085, 1.00000000],
        ]
    )
    cns = corr_normal_scores(x)
    assert_allclose(cns, res_cns, atol=1e-4)

    res_cnq = np.array([[1.0, 0.28, 0.12], [0.28, 1.0, 0.28], [0.12, 0.28, 1.00]])
    cnq = corr_quadrant(x)
    assert_allclose(cnq, res_cnq, atol=1e-4)


@pytest.mark.parametrize("case", ["even", "odd", "ties"])
def test_corr_quadrant_normalize(case):
    # sign(x - median) is -1, 0 or 1, so the diagonal is the fraction of
    # observations that differ from the median: one for an even number of
    # distinct values, (nobs - 1) / nobs for an odd number and less with
    # ties at the median. normalize divides by the square roots.
    nobs = 41 if case == "odd" else 40
    rng = np.random.default_rng(5871)
    x = rng.standard_normal((nobs, 3))
    x[:, 1] += x[:, 0]
    if case == "ties":
        x[:, 2] = np.round(x[:, 2])
    frac = (x != np.median(x, 0)).mean(0)
    corr = corr_quadrant(x)
    assert_allclose(np.diag(corr), frac, rtol=1e-12)
    if case == "even":
        assert_allclose(frac, 1.0, rtol=1e-15)
    elif case == "odd":
        assert_allclose(frac, (nobs - 1) / nobs, rtol=1e-15)
    corr_norm = corr_quadrant(x, normalize=True)
    assert_allclose(corr_norm, corr / np.sqrt(np.outer(frac, frac)), rtol=1e-12)
    assert_allclose(np.diag(corr_norm), np.ones(3), rtol=1e-12)


@pytest.mark.parametrize("func", [corr_rank, corr_normal_scores, corr_quadrant])
def test_corr_one_variable(func):
    # The correlation matrix of a single variable is a 1x1 matrix. corr_rank
    # and corr_normal_scores returned a scalar, the shape of np.corrcoef.
    rng = np.random.default_rng(8446)
    x = rng.standard_normal((40, 1))
    corr = func(x)
    assert corr.shape == (1, 1)
    assert_allclose(corr, [[1.0]])
    # two variables are unchanged
    x2 = np.column_stack([x, x + rng.standard_normal((40, 1))])
    corr2 = func(x2)
    assert corr2.shape == (2, 2)
    assert_allclose(np.diag(corr2), 1.0)
    assert 0 < corr2[0, 1] < 1


@pytest.mark.parametrize("method", ["kendall", "quadrant", "spearman"])
def test_transform_corr_normal_possdef(method):
    # The correlation matrix is positive definite, the transformed matrix
    # is not; possdef was ignored. sin(pi / 2 * r) for Kendall's tau and
    # the quadrant correlation, 2 * sin(pi / 6 * r) for Spearman's rho.
    corr = np.array([[1.0, 0.7, 0.7], [0.7, 1.0, 0.0], [0.7, 0.0, 1.0]])
    assert np.linalg.eigvalsh(corr)[0] > 0
    if method == "spearman":
        corr_n = 2 * np.sin(np.pi / 6 * corr)
    else:
        corr_n = np.sin(np.pi / 2 * corr)
    assert np.linalg.eigvalsh(corr_n)[0] < -1e-3

    res = transform_corr_normal(corr, method, possdef=False)
    assert_allclose(res, corr_n, rtol=1e-13)

    # the negative eigenvalue clipped at 1e-15, then rescaled to unit diagonal
    evals, evecs = np.linalg.eigh(corr_n)
    clipped = (evecs * np.maximum(evals, 1e-15)) @ evecs.T
    std = np.sqrt(np.diag(clipped))
    expected = clipped / np.outer(std, std)
    res = transform_corr_normal(corr, method)
    assert_allclose(res, expected, rtol=1e-12)
    # a correlation matrix that is positive semidefinite
    assert_allclose(np.diag(res), np.ones(3), rtol=1e-13)
    assert_allclose(res, res.T, rtol=1e-13)
    assert np.linalg.eigvalsh(res)[0] > -1e-12
    # the variance depends on corr only, not on possdef
    res_var = transform_corr_normal(corr, method, return_var=True)
    assert_allclose(res_var.corr, res, rtol=1e-13)
    res_var0 = transform_corr_normal(corr, method, return_var=True, possdef=False)
    assert_allclose(res_var.var, res_var0.var, rtol=1e-13)

    # a DataFrame keeps its labels
    names = ["a", "b", "c"]
    corr_df = pd.DataFrame(corr, index=names, columns=names)
    res_df = transform_corr_normal(corr_df, method)
    assert isinstance(res_df, pd.DataFrame)
    assert list(res_df.columns) == names
    assert list(res_df.index) == names
    assert_allclose(res_df.to_numpy(), res, rtol=1e-13)

    # a positive definite transformed matrix is not changed, nor one with nan
    corr_pd = np.array([[1.0, 0.3, 0.2], [0.3, 1.0, 0.1], [0.2, 0.1, 1.0]])
    expected = transform_corr_normal(corr_pd, method, possdef=False)
    assert_equal(transform_corr_normal(corr_pd, method), expected)
    corr_nan = corr.copy()
    corr_nan[1, 2] = corr_nan[2, 1] = np.nan
    expected = corr_n.copy()
    expected[1, 2] = expected[2, 1] = np.nan
    assert_allclose(transform_corr_normal(corr_nan, method), expected, rtol=1e-13)
    # correlations in a 2-d array that is not square are transformed
    # elementwise
    corr_2d = corr[:2]
    expected = corr_n[:2]
    assert_allclose(transform_corr_normal(corr_2d, method), expected, rtol=1e-13)


def test_transform_corr_normal_possdef_pearson():
    # Pearson and Gaussian rank correlation matrices are returned unchanged,
    # also if they are not positive semidefinite
    corr = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, 0.1], [0.9, 0.1, 1.0]])
    assert np.linalg.eigvalsh(corr)[0] < 0
    for method in ["pearson", "gauss_rank"]:
        assert transform_corr_normal(corr, method) is corr


def test_transform_corr_normal_spearman_var_matrix():
    # The variance of the normalized Spearman correlation is an even function
    # of rho. A correlation matrix, or values of both signs, raised a
    # ValueError because odeint needs monotonic time points.
    corr = np.array([[1.0, -0.5, 0.2], [-0.5, 1.0, 0.8], [0.2, 0.8, 1.0]])
    # corr and its transform are not positive semidefinite; possdef=False
    # keeps the elementwise transform
    res = transform_corr_normal(corr, "spearman", return_var=True, possdef=False)
    assert_allclose(res.corr, 2 * np.sin(np.pi / 6 * corr), rtol=1e-13)
    assert res.var.shape == (3, 3)
    assert_allclose(res.var, res.var.T, rtol=1e-13)
    # each element as a single correlation; odeint integrates over the
    # sorted absolute values of all elements, so the results only agree to
    # the accuracy of the integration
    for r in [0.2, -0.5, 0.8]:
        var_r = transform_corr_normal(r, "spearman", return_var=True).var
        assert_allclose(res.var[corr == r], var_r, rtol=1e-5)
    # the variance at a correlation of one is zero up to the integration error
    assert np.all(np.diag(res.var) < 1e-3)

    # a 1-d array with both signs, against the positive values one at a time
    res = transform_corr_normal(np.array([-0.5, 0.2]), "spearman", return_var=True)
    expected = [
        transform_corr_normal(r, "spearman", return_var=True).var
        for r in [0.5, 0.2]
    ]
    assert_allclose(res.var, expected, rtol=1e-5)


@pytest.mark.parametrize("method", ["kendall", "spearman", "quadrant"])
def test_transform_corr_normal_r(method):
    # R ccaPP: corKendall, corSpearman and corQuadrant with consistent=FALSE and
    # TRUE for data with ties
    corr = np.array(results_r[f"{method}_raw"])
    expected = results_r[f"{method}_consistent"]
    assert_allclose(transform_corr_normal(corr, method), expected, rtol=1e-12)
    if method != "quadrant":
        # R copula: iTau and iRho of the normal copula
        res = results_r["transform"]
        assert_allclose(
            transform_corr_normal(res["corr"], method), res[method], rtol=1e-12
        )


@pytest.mark.parametrize(
    "method, rtol",
    [
        ("kendall", 1e-12),
        # rtol: the variance is integrated with the default tolerance of odeint
        ("spearman", 1e-4),
    ],
)
def test_transform_corr_normal_var_influence_function(method, rtol):
    # R: numerical integral of the squared influence function at the bivariate
    # normal distribution, with the normal probabilities of pbivnorm
    res = results_r["transform"]
    rho = np.array(res["corr"])
    if method == "spearman":
        corr = 6 / np.pi * np.arcsin(rho / 2)
    else:
        corr = 2 / np.pi * np.arcsin(rho)
    var = transform_corr_normal(corr, method, return_var=True).var
    assert_allclose(var, res[f"var_{method}"], rtol=rtol)


def test_corr_normal_scores_r():
    # R rococo::gauss.cor for each pair of variables, the data have ties
    corr = corr_normal_scores(data_cov[VARIABLES])
    assert_allclose(corr, results_r["gauss_rank"], rtol=1e-12)


@pytest.mark.parametrize("nobs, name", [(60, "quadrant"), (59, "quadrant_odd")])
def test_corr_quadrant_r(nobs, name):
    # R ccaPP::corQuadrant for each pair of variables. It divides the sum of the
    # signs by the number of observations with neither variable at its median,
    # corr_quadrant divides by nobs.
    x = data_cov[VARIABLES].to_numpy()[:nobs]
    off_median = (x != np.median(x, 0)).astype(float)
    nobs_pairs = off_median.T @ off_median
    assert nobs_pairs.min() < nobs
    corr = corr_quadrant(x) * nobs / nobs_pairs
    assert_allclose(corr, results_r[name], rtol=1e-12, atol=1e-15)  # atol for zeros


@pytest.mark.parametrize("normalize, name", [(False, "tanh_cov"), (True, "tanh_corr")])
def test_corr_quadrant_transform_r(normalize, name):
    # R cov.wt(center=FALSE, method="ML") of tanh(x - median)
    corr = corr_quadrant(data_cov[VARIABLES], transform=np.tanh, normalize=normalize)
    assert_allclose(corr, results_r[name], rtol=1e-12)
