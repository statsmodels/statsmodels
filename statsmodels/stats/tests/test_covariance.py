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


def test_transform_corr_normal():

    # numbers from footnote of Table 1 Boudt, Cornelissen, Croux 2012
    vp, vgr, vs, vk, vmcd = np.array(
        [[0.92, 0.92, 1.02, 1.01, 1.45], [0.13, 0.13, 0.16, 0.15, 0.20]]
    ).T

    rho = np.array([0.2, 0.8])
    for method in ["pearson", "gauss_rank"]:
        r, v = transform_corr_normal(rho, method, return_var=True)
        assert_equal(r, rho)
        assert_allclose(v, vp, atol=0.05)

    method = "kendal"
    r, v = transform_corr_normal(rho, method, return_var=True)
    # hardcoded transformation from BCC 2012 (round trip test)
    assert_allclose(2 / np.pi * np.arcsin(r), rho, atol=0.05)
    assert_allclose(v, vk, atol=0.05)

    method = "quadrant"
    rho_ = 0.8  # Croux, Dehon 2010
    r, v = transform_corr_normal(rho_, method, return_var=True)
    # hardcoded transformation from BCC 2012 (round trip test)
    assert_allclose(2 / np.pi * np.arcsin(r), rho_, atol=0.05)
    assert_allclose(v, 0.58, atol=0.05)

    method = "spearman"
    r, v = transform_corr_normal(rho, method, return_var=True)
    # hardcoded transformation from BCC 2012 (round trip test)
    assert_allclose(6 / np.pi * np.arcsin(r / 2), rho, atol=0.05)
    assert_allclose(v, vs, atol=0.05)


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


def test_transform_corr_normal_spearman_var_matrix():
    # The variance of the normalized Spearman correlation is an even function
    # of rho. A correlation matrix, or values of both signs, raised a
    # ValueError because odeint needs monotonic time points.
    corr = np.array([[1.0, -0.5, 0.2], [-0.5, 1.0, 0.8], [0.2, 0.8, 1.0]])
    res = transform_corr_normal(corr, "spearman", return_var=True)
    assert_allclose(res.corr, 2 * np.sin(np.pi / 6 * corr), rtol=1e-13)
    assert res.var.shape == (3, 3)
    assert_allclose(res.var, res.var.T, rtol=1e-13)
    # each element as a single correlation; odeint integrates over the
    # sorted absolute values of all elements, so the results only agree to
    # the accuracy of the integration
    for r in [0.2, -0.5, 0.8]:
        var_r = transform_corr_normal(r, "spearman", return_var=True).var
        assert_allclose(res.var[corr == r], var_r[0], rtol=1e-5)
    # Boudt, Cornelissen and Croux (2012), see test_transform_corr_normal
    assert_allclose(res.var[0, 2], 1.02, atol=0.05)
    assert_allclose(res.var[1, 2], 0.16, atol=0.05)
    # the variance at a correlation of one is zero up to the integration error
    assert np.all(np.diag(res.var) < 1e-3)

    # a 1-d array with both signs, against the positive values one at a time
    res = transform_corr_normal(np.array([-0.5, 0.2]), "spearman", return_var=True)
    expected = [
        transform_corr_normal(r, "spearman", return_var=True).var[0]
        for r in [0.5, 0.2]
    ]
    assert_allclose(res.var, expected, rtol=1e-5)
