"""Tests for finding a positive semi-definite correlation or covariance matrix

Created on Mon May 27 12:07:02 2013

Author: Josef Perktold
"""

from statsmodels.compat.platform import PLATFORM_OSX
from statsmodels.compat.scipy import RANDOM_STATE_RNG

from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import sparse

from statsmodels.stats.correlation_tools import (
    FactoredPSDMatrix,
    _project_correlation_factors,
    _spg_optim,
    corr_clipped,
    corr_nearest,
    corr_nearest_factor,
    corr_thresholded,
    cov_nearest,
    cov_nearest_factor_homog,
)
from statsmodels.tools.sm_exceptions import (
    IterationLimitWarning,
    SpecificationWarning,
)
from statsmodels.tools.testing import Holder, warns_or_none

from .results.results_covariance_tools import results_r

ITER_LIMIT = r"\s*Maximum iteration reached"


def norm_f(x, y):
    """Frobenious norm (squared sum) of difference between two arrays"""
    d = ((x - y) ** 2).sum()
    return np.sqrt(d)


# R library Matrix results
cov1_r = Holder()
# > nc  <- nearPD(pr, conv.tol = 1e-7, keepDiag = TRUE, doDykstra =FALSE, corr=TRUE)
# > cat_items(nc, prefix="cov1_r.")
cov1_r.mat = """<S4 object of class structure("dpoMatrix", package = "Matrix")>"""
cov1_r.eigenvalues = np.array(
    [
        4.197315628646795,
        0.7540460243978023,
        0.5077608149667492,
        0.3801267599652769,
        0.1607508970775889,
        4.197315628646795e-08,
    ]
)
cov1_r.corr = """TRUE"""
cov1_r.normF = 0.0743805226512533
cov1_r.iterations = 11
cov1_r.rel_tol = 8.288594638441735e-08
cov1_r.converged = """TRUE"""
# > mkarray2(as.matrix(nc$mat), name="cov1_r.mat")
cov1_r.mat = np.array(
    [
        1,
        0.487968018215892,
        0.642651880010906,
        0.4906386709070835,
        0.6440990530811909,
        0.8087111845493985,
        0.487968018215892,
        1,
        0.5141147294352735,
        0.2506688108312097,
        0.672351311297074,
        0.725832055882795,
        0.642651880010906,
        0.5141147294352735,
        1,
        0.596827778712154,
        0.5821917790519067,
        0.7449631633814129,
        0.4906386709070835,
        0.2506688108312097,
        0.596827778712154,
        1,
        0.729882058012399,
        0.772150225146826,
        0.6440990530811909,
        0.672351311297074,
        0.5821917790519067,
        0.729882058012399,
        1,
        0.813191720191944,
        0.8087111845493985,
        0.725832055882795,
        0.7449631633814129,
        0.772150225146826,
        0.813191720191944,
        1,
    ]
).reshape(6, 6, order="F")


cov_r = Holder()
# nc  <- nearPD(pr+0.01*diag(6), conv.tol = 1e-7, keepDiag = TRUE, doDykstra =FALSE, corr=FALSE)
# > cat_items(nc, prefix="cov_r.")
# cov_r.mat = '''<S4 object of class structure("dpoMatrix", package = "Matrix")>'''
cov_r.eigenvalues = np.array(
    [
        4.209897516692652,
        0.7668341923072066,
        0.518956980021938,
        0.390838551407132,
        0.1734728460460068,
        4.209897516692652e-08,
    ]
)
cov_r.corr = """FALSE"""
cov_r.normF = 0.0623948693159157
cov_r.iterations = 11
cov_r.rel_tol = 5.83987595937896e-08
cov_r.converged = """TRUE"""

# > mkarray2(as.matrix(nc$mat), name="cov_r.mat")
cov_r.mat = np.array(
    [
        1.01,
        0.486207476951913,
        0.6428524769306785,
        0.4886092840296514,
        0.645175579158233,
        0.811533860074678,
        0.486207476951913,
        1.01,
        0.514394615153752,
        0.2478398278204047,
        0.673852495852274,
        0.7297661648968664,
        0.6428524769306785,
        0.514394615153752,
        1.01,
        0.5971503271420517,
        0.582018469844712,
        0.7445177382760834,
        0.4886092840296514,
        0.2478398278204047,
        0.5971503271420517,
        1.01,
        0.73161232298669,
        0.7766852947049376,
        0.645175579158233,
        0.673852495852274,
        0.582018469844712,
        0.73161232298669,
        1.01,
        0.8107916469252828,
        0.811533860074678,
        0.7297661648968664,
        0.7445177382760834,
        0.7766852947049376,
        0.8107916469252828,
        1.01,
    ]
).reshape(6, 6, order="F")


def test_corr_psd():
    # test positive definite matrix is unchanged
    x = np.array([[1, -0.2, -0.9], [-0.2, 1, -0.2], [-0.9, -0.2, 1]])

    y = corr_nearest(x, n_fact=100)
    # print np.max(np.abs(x - y))
    assert_almost_equal(x, y, decimal=14)

    y = corr_clipped(x)
    assert_almost_equal(x, y, decimal=14)

    y = cov_nearest(x, n_fact=100)
    assert_almost_equal(x, y, decimal=14)

    x2 = x + 0.001 * np.eye(3)
    y = cov_nearest(x2, n_fact=100)
    assert_almost_equal(x2, y, decimal=14)


def test_corr_nearest_not_square():
    with pytest.raises(ValueError, match="not square"):
        corr_nearest(np.ones((2, 3)))


def tridiag_nearest():
    """
    A tridiagonal matrix with 0.6 off the diagonal, which is not positive
    semidefinite, and its nearest correlation matrix
    """
    k = 10
    corr = np.eye(k) + 0.6 * (np.eye(k, k=1) + np.eye(k, k=-1))
    # The elements above the diagonal, row by row, from R 4.6.2, Matrix 1.7.6:
    # nearPD(corr, corr = TRUE, keepDiag = FALSE, do2eigen = FALSE,
    #        conv.tol = 1e-15, maxit = 100000)
    upper = [
        # row 1
        0.592959729935287, 0.009265154709261, -0.010103221219940,
        0.009530803931088, -0.007889232275034, 0.005736091746995,
        -0.003634287432680, 0.001964230514295, -0.000814168974555,
        # row 2
        0.582553001690082, 0.019245821760586, -0.018463845932069,
        0.015657096174895, -0.011778928955428, 0.007819373890999,
        -0.004479148035487, 0.001964230514295,
        # row 3
        0.573636145131580, 0.025996831102608, -0.022883294416330,
        0.018080806256074, -0.012757756025028, 0.007819373890999,
        -0.003634287432680,
        # row 4
        0.568782498082855, 0.028802737519431, -0.024074910887334,
        0.018080806256074, -0.011778928955428, 0.005736091746995,
        # row 5
        0.567448792524547, 0.028802737519431, -0.022883294416330,
        0.015657096174896, -0.007889232275035,
        # row 6
        0.568782498082854, 0.025996831102608, -0.018463845932069,
        0.009530803931088,
        # rows 7 to 9
        0.573636145131581, 0.019245821760586, -0.010103221219940,
        0.582553001690084, 0.009265154709261,
        0.592959729935286,
    ]  # fmt: skip
    nearest = np.eye(k)
    nearest[np.triu_indices(k, 1)] = upper
    nearest = np.triu(nearest) + np.triu(nearest, 1).T
    return corr, nearest


@pytest.mark.parametrize("func", ["corr_nearest", "cov_nearest"])
def test_corr_nearest_converged(func):
    # The iterations stopped only when no eigenvalue was clipped, which
    # rounding prevents for most matrices with 10 or more columns, so that
    # all iterations ran and an IterationLimitWarning was issued
    corr, nearest = tridiag_nearest()
    std = np.arange(1.0, 11.0)
    with warnings.catch_warnings(action="error", category=IterationLimitWarning):
        if func == "corr_nearest":
            res = corr_nearest(corr)
        else:
            cov = corr * np.outer(std, std)
            res = cov_nearest(cov, method="nearest") / np.outer(std, std)
    assert_allclose(res, nearest, rtol=1e-8)


def test_corr_nearest_iteration_limit():
    # The iterations converge after about 16 iterations; with 5 the limit is
    # reached and the last iterate, with a unit diagonal, is returned
    corr, nearest = tridiag_nearest()
    with pytest.warns(IterationLimitWarning, match=ITER_LIMIT):
        res = corr_nearest(corr, n_fact=0.5)
    assert_allclose(np.diag(res), np.ones(10), rtol=1e-14)
    assert np.abs(res - nearest).max() > 1e-6


@pytest.mark.parametrize("method", ["clipped", "nearest"])
def test_cov_nearest_return_all(method):
    # The intermediate results: std is the square root of the diagonal of
    # cov, corr the nearest correlation matrix of cov2corr(cov), and the
    # returned cov is corr scaled back by std
    from statsmodels.stats.correlation_tools import CovNearestResult

    std = np.array([1.0, 2.0, 3.0])
    corr = np.array([[1, -0.9, -0.9], [-0.9, 1, -0.9], [-0.9, -0.9, 1]])
    cov = corr * np.outer(std, std)
    with warnings.catch_warnings(action="error", category=IterationLimitWarning):
        if method == "clipped":
            corr_expected = corr_clipped(corr)
        else:
            corr_expected = corr_nearest(corr)
        res = cov_nearest(cov, method=method, return_all=True)
        res_obj = cov_nearest(cov, method=method, result_object=True)
        res_cov = cov_nearest(cov, method=method)
    assert isinstance(res, CovNearestResult)
    assert_allclose(res.std, std, rtol=1e-13)
    assert_allclose(res.corr, corr_expected, rtol=1e-10, atol=1e-13)
    assert_allclose(res.cov, res.corr * np.outer(std, std), rtol=1e-13)
    assert np.linalg.eigvalsh(res.cov).min() > -1e-10
    assert_allclose(res.cov, res_cov, rtol=1e-13)
    cov_, corr_, std_ = res_obj
    assert_allclose(cov_, res.cov, rtol=1e-13)
    assert_allclose(corr_, res.corr, rtol=1e-13)
    assert_allclose(std_, res.std, rtol=1e-13)


@pytest.mark.parametrize("method", ["clipped", "nearest"])
def test_cov_nearest_min_diag(method):
    # GH#9675 cov_nearest returns nan for a zero or negative diagonal because
    # the conversion to a correlation matrix divides by a zero standard
    # deviation. min_diag raises such diagonal elements to a positive floor.
    from statsmodels.tools.sm_exceptions import SpecificationWarning

    # default behavior is unchanged: a zero on the diagonal still yields nan
    mat = np.array([[2.0, 0.0], [0.0, 0.0]])
    # the zero diagonal element gives a 0 / 0 in the conversion to correlation
    with warns_or_none(RuntimeWarning, match="invalid value encountered in divide"):
        res_default = cov_nearest(mat, method=method)
    assert np.isnan(res_default).any()

    # min_diag clips the zero diagonal element and warns
    with pytest.warns(SpecificationWarning):
        res = cov_nearest(mat, method=method, min_diag=1e-8)
    assert not np.isnan(res).any()
    assert_allclose(res, [[2.0, 0.0], [0.0, 1e-8]], atol=1e-12)
    # result is positive semi-definite and the input is not modified
    assert np.linalg.eigvalsh(res).min() >= -1e-12
    assert_allclose(mat, [[2.0, 0.0], [0.0, 0.0]])

    # a negative diagonal element is also corrected
    neg = np.array([[2.0, 0.0], [0.0, -1e-8]])
    with pytest.warns(SpecificationWarning):
        res_neg = cov_nearest(neg, method=method, min_diag=1e-8)
    assert not np.isnan(res_neg).any()
    assert np.diag(res_neg).min() >= 1e-8 - 1e-20

    # no warning and no change when the diagonal is already above min_diag
    good = np.array([[2.0, 0.1], [0.1, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", SpecificationWarning)
        res_good = cov_nearest(good, method=method, min_diag=1e-8)
    assert not np.isnan(res_good).any()


class CheckCorrPSDMixin:

    def test_nearest(self):
        x = self.x
        res_r = self.res
        with warnings.catch_warnings(action="error", category=IterationLimitWarning):
            y = corr_nearest(x, threshold=1e-7, n_fact=100)
        # print np.max(np.abs(x - y))
        assert_almost_equal(y, res_r.mat, decimal=3)
        d = norm_f(x, y)
        assert_allclose(d, res_r.normF, rtol=0.0015)
        evals = np.linalg.eigvalsh(y)
        # print 'evals', evals / res_r.eigenvalues[::-1] - 1
        assert_allclose(evals, res_r.eigenvalues[::-1], rtol=0.003, atol=1e-7)
        # print evals[0] / 1e-7 - 1
        assert_allclose(evals[0], 1e-7, rtol=1e-6)

    def test_clipped(self):
        x = self.x
        res_r = self.res
        y = corr_clipped(x, threshold=1e-7)
        # print np.max(np.abs(x - y)), np.max(np.abs((x - y) / y))
        assert_almost_equal(y, res_r.mat, decimal=1)
        d = norm_f(x, y)
        assert_allclose(d, res_r.normF, rtol=0.15)

        evals = np.linalg.eigvalsh(y)
        assert_allclose(evals, res_r.eigenvalues[::-1], rtol=0.1, atol=1e-7)
        assert_allclose(evals[0], 1e-7, rtol=0.02)

    def test_cov_nearest(self):
        x = self.x
        res_r = self.res
        with warnings.catch_warnings(action="error", category=IterationLimitWarning):
            y = cov_nearest(x, method="nearest", threshold=1e-7)
        # print np.max(np.abs(x - y))
        assert_almost_equal(y, res_r.mat, decimal=2)
        d = norm_f(x, y)
        assert_allclose(d, res_r.normF, rtol=0.0015)


class TestCovPSD:

    @classmethod
    def setup_class(cls):
        x = np.array(
            [
                1,
                0.477,
                0.644,
                0.478,
                0.651,
                0.826,
                0.477,
                1,
                0.516,
                0.233,
                0.682,
                0.75,
                0.644,
                0.516,
                1,
                0.599,
                0.581,
                0.742,
                0.478,
                0.233,
                0.599,
                1,
                0.741,
                0.8,
                0.651,
                0.682,
                0.581,
                0.741,
                1,
                0.798,
                0.826,
                0.75,
                0.742,
                0.8,
                0.798,
                1,
            ]
        ).reshape(6, 6)
        cls.x = x + 0.01 * np.eye(6)
        cls.res = cov_r

    def test_cov_nearest(self):
        x = self.x
        res_r = self.res
        with warnings.catch_warnings(action="error", category=IterationLimitWarning):
            y = cov_nearest(x, method="nearest")
        # print np.max(np.abs(x - y))
        assert_almost_equal(y, res_r.mat, decimal=3)
        d = norm_f(x, y)
        assert_allclose(d, res_r.normF, rtol=0.001)

        y = cov_nearest(x, method="clipped")
        # print np.max(np.abs(x - y))
        assert_almost_equal(y, res_r.mat, decimal=2)
        d = norm_f(x, y)
        assert_allclose(d, res_r.normF, rtol=0.15)


class TestCorrPSD1(CheckCorrPSDMixin):

    @classmethod
    def setup_class(cls):
        x = np.array(
            [
                1,
                0.477,
                0.644,
                0.478,
                0.651,
                0.826,
                0.477,
                1,
                0.516,
                0.233,
                0.682,
                0.75,
                0.644,
                0.516,
                1,
                0.599,
                0.581,
                0.742,
                0.478,
                0.233,
                0.599,
                1,
                0.741,
                0.8,
                0.651,
                0.682,
                0.581,
                0.741,
                1,
                0.798,
                0.826,
                0.75,
                0.742,
                0.8,
                0.798,
                1,
            ]
        ).reshape(6, 6)
        cls.x = x
        cls.res = cov1_r


def test_corr_clipped_r():
    # R sfsmisc::posdefify(method="someEVadd"), whose eps.ev is relative to the
    # largest eigenvalue: eps.ev = threshold / max(eigenvalues)
    res = results_r["clip"]
    corr = np.array(res["corr"])
    for threshold, name in zip(res["threshold"], ["corr0", "corr1"], strict=True):
        assert_allclose(corr_clipped(corr, threshold), res[name], rtol=1e-12)


def test_cov_nearest_clipped_r():
    # as test_corr_clipped_r, rescaled to the variances. min_diag=2 raises the
    # variances -0.1 and 0.25, in R before the conversion to a correlation.
    res = results_r["clip"]
    cov = np.array(res["corr"]) * np.outer(res["sd"], res["sd"])
    assert_allclose(cov_nearest(cov, threshold=0.05), res["cov1"], rtol=1e-12)
    with pytest.warns(SpecificationWarning):
        cov = cov_nearest(np.array(res["cov_neg"]), threshold=0.05, min_diag=2)
    assert_allclose(cov, res["cov_min_diag"], rtol=1e-12)


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_corr_nearest_factor_r(rank):
    # R psych::fa(fm="minres"), for a target without exact factor structure
    target = np.array(results_r["factor"]["corr"])
    expected = np.array(results_r["factor"][f"fit{rank}"])
    res = corr_nearest_factor(target, rank, rng=np.random.default_rng(0))
    assert res.Converged
    # the communalities, 1 - diag, are the diagonal of the R result
    fitted = res.corr.to_matrix() - np.diag(res.corr.diag)
    # atol: both are iterative optimizers, the largest difference is 2.2e-6
    assert_allclose(fitted, expected, rtol=0, atol=5e-6)


@pytest.mark.parametrize("threshold", [0, 1e-15, 1e-10, 1e-6])
def test_corrpsd_threshold(threshold):
    x = np.array([[1, -0.9, -0.9], [-0.9, 1, -0.9], [-0.9, -0.9, 1]])

    with warnings.catch_warnings(action="error", category=IterationLimitWarning):
        y = corr_nearest(x, n_fact=100, threshold=threshold)
    evals = np.linalg.eigvalsh(y)
    assert_allclose(evals[0], threshold, rtol=1e-6, atol=1e-15)

    y = corr_clipped(x, threshold=threshold)
    evals = np.linalg.eigvalsh(y)
    assert_allclose(evals[0], threshold, rtol=0.25, atol=1e-15)

    with warnings.catch_warnings(action="error", category=IterationLimitWarning):
        y = cov_nearest(x, method="nearest", n_fact=100, threshold=threshold)
    evals = np.linalg.eigvalsh(y)
    assert_allclose(evals[0], threshold, rtol=1e-6, atol=1e-15)

    y = cov_nearest(x, n_fact=100, threshold=threshold)
    evals = np.linalg.eigvalsh(y)
    assert_allclose(evals[0], threshold, rtol=0.25, atol=1e-15)


@pytest.mark.parametrize(
    "dtype", [np.int64, np.int32, np.uint8, np.bool_, np.float64]
)
def test_corr_thresholded_integer_data(dtype):
    # Integer data could not be standardized in place
    rs = np.random.RandomState(5681941)
    data = rs.randint(0, 5, size=(6, 40))
    data[3] = data[0] + data[1]
    if dtype is np.bool_:
        data = data > 2
    data = data.astype(dtype)
    data_orig = data.copy()
    fcor = np.corrcoef(data.astype(np.float64))
    fcor *= np.abs(fcor) >= 0.2
    tcor = corr_thresholded(data, 0.2)
    assert_allclose(tcor.toarray(), fcor, rtol=1e-12)
    # the input is not changed
    assert data.dtype == dtype
    assert_equal(data, data_orig)


class Test_Factor:

    def test_corr_nearest_factor_arrpack(self):

        # regression results for svds call
        u2 = np.array(
            [
                [
                    6.39407581e-19,
                    9.15225947e-03,
                    1.82631698e-02,
                    2.72917181e-02,
                    3.61975557e-02,
                    4.49413101e-02,
                    5.34848732e-02,
                    6.17916613e-02,
                    6.98268388e-02,
                    7.75575058e-02,
                    8.49528448e-02,
                    9.19842264e-02,
                    9.86252769e-02,
                    1.04851906e-01,
                    1.10642305e-01,
                    1.15976906e-01,
                    1.20838331e-01,
                    1.25211306e-01,
                    1.29082570e-01,
                    1.32440778e-01,
                    1.35276397e-01,
                    1.37581605e-01,
                    1.39350201e-01,
                    1.40577526e-01,
                    1.41260396e-01,
                    1.41397057e-01,
                    1.40987160e-01,
                    1.40031756e-01,
                    1.38533306e-01,
                    1.36495727e-01,
                    1.33924439e-01,
                    1.30826443e-01,
                    1.27210404e-01,
                    1.23086750e-01,
                    1.18467769e-01,
                    1.13367717e-01,
                    1.07802909e-01,
                    1.01791811e-01,
                    9.53551023e-02,
                    8.85157320e-02,
                    8.12989329e-02,
                    7.37322125e-02,
                    6.58453049e-02,
                    5.76700847e-02,
                    4.92404406e-02,
                    4.05921079e-02,
                    3.17624629e-02,
                    2.27902803e-02,
                    1.37154584e-02,
                    4.57871801e-03,
                    -4.57871801e-03,
                    -1.37154584e-02,
                    -2.27902803e-02,
                    -3.17624629e-02,
                    -4.05921079e-02,
                    -4.92404406e-02,
                    -5.76700847e-02,
                    -6.58453049e-02,
                    -7.37322125e-02,
                    -8.12989329e-02,
                    -8.85157320e-02,
                    -9.53551023e-02,
                    -1.01791811e-01,
                    -1.07802909e-01,
                    -1.13367717e-01,
                    -1.18467769e-01,
                    -1.23086750e-01,
                    -1.27210404e-01,
                    -1.30826443e-01,
                    -1.33924439e-01,
                    -1.36495727e-01,
                    -1.38533306e-01,
                    -1.40031756e-01,
                    -1.40987160e-01,
                    -1.41397057e-01,
                    -1.41260396e-01,
                    -1.40577526e-01,
                    -1.39350201e-01,
                    -1.37581605e-01,
                    -1.35276397e-01,
                    -1.32440778e-01,
                    -1.29082570e-01,
                    -1.25211306e-01,
                    -1.20838331e-01,
                    -1.15976906e-01,
                    -1.10642305e-01,
                    -1.04851906e-01,
                    -9.86252769e-02,
                    -9.19842264e-02,
                    -8.49528448e-02,
                    -7.75575058e-02,
                    -6.98268388e-02,
                    -6.17916613e-02,
                    -5.34848732e-02,
                    -4.49413101e-02,
                    -3.61975557e-02,
                    -2.72917181e-02,
                    -1.82631698e-02,
                    -9.15225947e-03,
                    -3.51829569e-17,
                ]
            ]
        ).T
        s2 = np.array([24.88812183])

        d = 100
        dm = 1

        # Construct a test matrix with exact factor structure
        X = np.zeros((d, dm), dtype=np.float64)
        x = np.linspace(0, 2 * np.pi, d)
        for j in range(dm):
            X[:, j] = np.sin(x * (j + 1))
        _project_correlation_factors(X)
        X *= 0.7
        mat = np.dot(X, X.T)
        np.fill_diagonal(mat, 1.0)

        from scipy.sparse.linalg import svds

        rs = np.random.RandomState(32182181)
        u, s, vt = svds(mat, dm, **{RANDOM_STATE_RNG: rs})

        # difference in sign
        dsign = np.sign(u[1]) * np.sign(u2[1])

        assert_allclose(u, dsign * u2, rtol=1e-6, atol=1e-14)
        assert_allclose(s, s2, rtol=1e-6)

    @pytest.mark.parametrize("case", ["boundary", "ones"])
    def test_corr_nearest_factor_zero_diag(self, case):
        # Rows of the factor with unit norm give a zero diagonal, for which
        # the FactoredPSDMatrix was infinite or raised a LinAlgError: a target
        # of ones that a rank 1 factor fits exactly, and a target whose
        # nearest rank 1 factor has a row of unit norm
        if case == "ones":
            corr = np.ones((5, 5))
        else:
            corr = np.array([[1, 0.9, 0.9], [0.9, 1, 0.1], [0.9, 0.1, 1]])
        rslt = corr_nearest_factor(corr, 1, rng=0)
        fac = rslt.corr
        assert np.all(fac.diag >= np.finfo(np.float64).eps)
        assert np.isfinite(fac.scales).all()
        assert np.isfinite(fac.logdet())
        mat = fac.to_matrix()
        # a correlation matrix: unit diagonal and positive semidefinite
        assert_allclose(np.diag(mat), np.ones(len(corr)), rtol=1e-12)
        assert np.linalg.eigvalsh(mat).min() > -1e-12
        assert rslt.Converged
        if case == "ones":
            assert_allclose(mat, corr, rtol=1e-12)
        else:
            # The nearest rank 1 factor is x = (1, t, t): the first element
            # is at its bound, as the objective decreases in it at 1, and t
            # minimizes 2 * (t - 0.9)**2 + (t**2 - 0.1)**2, the real root of
            # t**3 + 0.9 * t - 0.9 = 0
            roots = np.roots([1, 0, 0.9, -0.9])
            t = roots[np.abs(roots.imag) < 1e-8].real[0]
            x = np.array([1, t, t])
            expected = np.outer(x, x)
            np.fill_diagonal(expected, 1)
            assert_allclose(mat, expected, rtol=1e-6)
            # atol: the first diagonal element is 0, floored at eps
            assert_allclose(fac.diag, 1 - x**2, rtol=1e-6, atol=1e-15)

    @pytest.mark.parametrize("dm", [1, 2, 3])
    @pytest.mark.parametrize("kind", ["sin", "loadings"])
    def test_corr_nearest_factor(self, dm, kind):
        # A target with an exact factor structure, I + XX' - diag(XX'), is
        # recovered with the default settings. The one-factor fit of the
        # loadings stopped far from the target with Converged True, and the
        # other fits stopped at maxiter.
        if kind == "sin":
            d = 100
            X = np.zeros((d, dm), dtype=np.float64)
            x = np.linspace(0, 2 * np.pi, d)
            for j in range(dm):
                X[:, j] = np.sin(x * (j + 1))
            _project_correlation_factors(X)
            X *= 0.7
        else:
            # A factor that loads positively on all 20 variables, and further
            # factors with loadings of both signs
            rng = np.random.default_rng(5681945)
            X = rng.uniform(-0.5, 0.5, (20, dm))
            X[:, 0] = rng.uniform(0.3, 0.6, 20)
        mat = np.dot(X, X.T)
        np.fill_diagonal(mat, 1.0)

        # Try to recover the structure
        rslt = corr_nearest_factor(mat, dm, rng=np.random.default_rng(3280129))
        err_msg = f"rank={dm:d}, niter={len(rslt.objective_values):d}"
        assert rslt.Converged, err_msg
        # atol: the optimizer stops when the projected gradient is below
        # ctol=1e-6 in absolute terms, and elements of the target are close to
        # 0. The largest error is 1.7e-7 in these cases.
        mat1 = rslt.corr.to_matrix()
        assert_allclose(mat1, mat, rtol=1e-6, atol=2e-6, err_msg=err_msg)
        # The diagonal of the factor structure, 1 - sum(X**2, 1), follows only
        # from the off-diagonal elements and is less precise; the largest
        # error is 5.4e-7.
        assert_allclose(
            rslt.corr.diag, 1 - (X**2).sum(1), rtol=1e-6, atol=5e-6, err_msg=err_msg
        )

    @pytest.mark.parametrize("case", ["psd", "boundary"])
    def test_corr_nearest_factor_maxiter(self, case):
        # Stopping before convergence is reported in the result; the
        # factored matrix is still a correlation matrix, its diagonal is
        # 1 - sum(root**2, 1) + sum(root**2, 1). The boundary target is not
        # positive semidefinite: a row of its starting values has a sum of
        # squares above 1 and is scaled to unit norm.
        if case == "psd":
            x = np.linspace(0, 2 * np.pi, 20)
            root = 0.6 * np.column_stack([np.sin(x), np.cos(x)])
            mat = root @ root.T
            np.fill_diagonal(mat, 1.0)
            rank, maxiter = 2, 3
        else:
            mat = np.array([[1, 0.9, 0.9], [0.9, 1, 0.1], [0.9, 0.1, 1]])
            rank, maxiter = 1, 1
        rslt = corr_nearest_factor(
            mat, rank, maxiter=maxiter, rng=np.random.RandomState(3)
        )
        assert rslt.Converged is False
        assert rslt.Message == "spg_optim did not converge"
        assert len(rslt.objective_values) == maxiter + 1
        fit = rslt.corr.to_matrix()
        assert_allclose(np.diag(fit), np.ones(len(mat)), rtol=1e-13)
        # The last objective value is that of the returned fit, the sum of
        # squared differences of the off-diagonal elements
        off = ~np.eye(len(mat), dtype=bool)
        assert_allclose(
            rslt.objective_values[-1], ((fit - mat)[off] ** 2).sum(), rtol=1e-10
        )

    def test_corr_nearest_factor_matrix_type(self):
        # np.matrix is neither an ndarray nor a sparse matrix
        mat = np.eye(4) + 0.3 * (1 - np.eye(4))
        with pytest.warns(PendingDeprecationWarning, match="matrix subclass"):
            mat = np.matrix(mat)
        with pytest.raises(ValueError, match="Matrix type not supported"):
            corr_nearest_factor(mat, 1, rng=np.random.RandomState(3))

    @pytest.mark.slow
    @pytest.mark.parametrize("dm", [1, 2])
    @pytest.mark.skipif(PLATFORM_OSX, reason="Frequent random failure on OSX")
    def test_corr_nearest_factor_sparse(self, dm):
        # Test that result is the same if the input is dense or sparse
        d = 200

        # Generate a test matrix of factors
        X = np.zeros((d, dm), dtype=np.float64)
        x = np.linspace(0, 2 * np.pi, d)
        rs = np.random.RandomState(10)
        for j in range(dm):
            X[:, j] = np.sin(x * (j + 1)) + rs.randn(d)

        # Get the correlation matrix
        _project_correlation_factors(X)
        X *= 0.7
        mat = np.dot(X, X.T)
        np.fill_diagonal(mat, 1)

        # Threshold it
        mat.flat[np.abs(mat.flat) < 0.35] = 0.0
        smat = sparse.csr_array(mat)

        rs = np.random.RandomState(843631)
        dense_rslt = corr_nearest_factor(mat, dm, maxiter=10000, rng=rs)
        rs = np.random.RandomState(843631)
        sparse_rslt = corr_nearest_factor(smat, dm, maxiter=10000, rng=rs)

        mat_dense = dense_rslt.corr.to_matrix()
        mat_sparse = sparse_rslt.corr.to_matrix()

        assert dense_rslt.Converged is True
        assert sparse_rslt.Converged is True
        assert_allclose(mat_dense, mat_sparse, rtol=0.25, atol=1e-3)

    # Test on a quadratic function.
    @pytest.mark.skipif(PLATFORM_OSX, reason="Frequent random failure on OSX")
    def test_spg_optim(self):

        dm = 100

        ind = np.arange(dm)
        indmat = np.abs(ind[:, None] - ind[None, :])
        M = 0.8**indmat

        def obj(x):
            return np.dot(x, np.dot(M, x))

        def grad(x):
            return 2 * np.dot(M, x)

        def project(x):
            return x

        rs = np.random.RandomState(5681932)
        x = rs.normal(size=dm)
        rslt = _spg_optim(obj, grad, x, project)
        xnew = rslt.params
        assert rslt.Converged is True
        assert_almost_equal(obj(xnew), 0, decimal=3)

    def test_decorrelate(self):

        d = 30
        dg = np.linspace(1, 2, d)
        rs = np.random.RandomState(5681937)
        root = rs.normal(size=(d, 4))
        fac = FactoredPSDMatrix(dg, root)
        mat = fac.to_matrix()
        rmat = np.linalg.cholesky(mat)
        dcr = fac.decorrelate(rmat)
        idm = np.dot(dcr, dcr.T)
        assert_almost_equal(idm, np.eye(d))
        rs = np.random.RandomState(5681935)
        rhs = rs.normal(size=(d, 5))
        mat2 = np.dot(rhs.T, np.linalg.solve(mat, rhs))
        mat3 = fac.decorrelate(rhs)
        mat3 = np.dot(mat3.T, mat3)
        assert_almost_equal(mat2, mat3)

    def test_logdet(self):

        d = 30
        dg = np.linspace(1, 2, d)
        rs = np.random.RandomState(5681938)
        root = rs.normal(size=(d, 4))
        fac = FactoredPSDMatrix(dg, root)
        mat = fac.to_matrix()

        _, ld = np.linalg.slogdet(mat)
        ld2 = fac.logdet()

        assert_almost_equal(ld, ld2)

    @pytest.mark.parametrize("kind", ["list", "pandas"])
    def test_array_like_inputs(self, kind):
        # diag and root are array_like; a list root failed in to_matrix and
        # a Series diag in the constructor
        import pandas as pd

        d = 8
        dg = np.linspace(1, 2, d)
        rs = np.random.RandomState(5681940)
        root = rs.normal(size=(d, 2))
        if kind == "list":
            fac = FactoredPSDMatrix(dg.tolist(), root.tolist())
        else:
            fac = FactoredPSDMatrix(pd.Series(dg), pd.DataFrame(root))
        mat = np.diag(dg) + root @ root.T
        assert_allclose(fac.to_matrix(), mat, rtol=1e-13)
        rhs = rs.normal(size=(d, 3))
        assert_allclose(fac.solve(rhs), np.linalg.solve(mat, rhs), rtol=1e-10)
        assert_allclose(fac.logdet(), np.linalg.slogdet(mat)[1], rtol=1e-12)
        dcr = fac.decorrelate(rhs)
        assert_allclose(dcr.T @ dcr, rhs.T @ np.linalg.solve(mat, rhs), rtol=1e-10)

    @pytest.mark.parametrize("kind", ["array", "list"])
    def test_root_one_dimensional(self, kind):
        # A 1-d root is a single column, Diag + root root'. It added
        # sum(root**2) to every element in to_matrix instead.
        d = 6
        dg = np.linspace(1, 2, d)
        rng = np.random.default_rng(5681943)
        root = rng.standard_normal(d)
        fac = FactoredPSDMatrix(dg, root if kind == "array" else root.tolist())
        mat = np.diag(dg) + np.outer(root, root)
        assert fac.root.shape == (d, 1)
        assert_allclose(fac.to_matrix(), mat, rtol=1e-13)
        rhs = rng.standard_normal((d, 2))
        assert_allclose(fac.solve(rhs), np.linalg.solve(mat, rhs), rtol=1e-10)
        assert_allclose(fac.logdet(), np.linalg.slogdet(mat)[1], rtol=1e-12)
        dcr = fac.decorrelate(rhs)
        assert_allclose(dcr.T @ dcr, rhs.T @ np.linalg.solve(mat, rhs), rtol=1e-10)

    def test_solve(self):

        d = 30
        dg = np.linspace(1, 2, d)
        rs = np.random.RandomState(5681934)
        root = rs.normal(size=(d, 2))
        fac = FactoredPSDMatrix(dg, root)
        rhs = rs.normal(size=(d, 5))
        sr1 = fac.solve(rhs)
        mat = fac.to_matrix()
        sr2 = np.linalg.solve(mat, rhs)
        assert_almost_equal(sr1, sr2)

    @pytest.mark.parametrize("kind", ["array", "list", "series"])
    @pytest.mark.parametrize("method", ["solve", "decorrelate"])
    def test_rhs_vector(self, method, kind):
        # A 1-d rhs was broadcast against diag to a square matrix
        rng = np.random.default_rng(5681945)
        fac = FactoredPSDMatrix(np.linspace(1, 2, 6), rng.standard_normal((6, 2)))
        rhs = rng.standard_normal(6)
        vector = {"array": rhs, "list": rhs.tolist(), "series": pd.Series(rhs)}
        res = getattr(fac, method)(vector[kind])
        assert res.shape == (6,)
        assert_allclose(res, getattr(fac, method)(rhs[:, None])[:, 0], rtol=1e-13)

    @pytest.mark.parametrize("diag", [2.5, 2, [2.5], np.linspace(1, 2, 6)[:, None]])
    def test_diag_shapes(self, diag):
        # A single value was only used once in logdet and added to every
        # element in to_matrix. A column raised.
        rng = np.random.default_rng(5681946)
        root = rng.standard_normal((6, 2))
        fac = FactoredPSDMatrix(diag, root)
        mat = np.diag(np.ravel(diag) * np.ones(6)) + root @ root.T
        assert_allclose(fac.to_matrix(), mat, rtol=1e-13)
        assert_allclose(fac.logdet(), np.linalg.slogdet(mat)[1], rtol=1e-12)
        rhs = rng.standard_normal((6, 2))
        assert_allclose(fac.solve(rhs), np.linalg.solve(mat, rhs), rtol=1e-10)

    @pytest.mark.parametrize("method", ["solve", "decorrelate"])
    def test_rhs_dataframe(self, method):
        # A DataFrame rhs gives a DataFrame with the same values
        import pandas as pd

        d = 10
        rs = np.random.RandomState(5681939)
        fac = FactoredPSDMatrix(np.linspace(1, 2, d), rs.normal(size=(d, 2)))
        rhs = rs.normal(size=(d, 3))
        rhs_df = pd.DataFrame(rhs, columns=["a", "b", "c"])
        res = getattr(fac, method)(rhs_df)
        assert isinstance(res, pd.DataFrame)
        assert list(res.columns) == ["a", "b", "c"]
        assert_allclose(res.values, getattr(fac, method)(rhs), rtol=1e-13)
        if method == "solve":
            expected = np.linalg.solve(fac.to_matrix(), rhs)
            assert_allclose(res.values, expected, rtol=1e-10)

    @pytest.mark.parametrize("dm", [1, 2])
    def test_cov_nearest_factor_homog(self, dm):

        d = 100

        # Construct a test matrix with exact factor structure
        X = np.zeros((d, dm), dtype=np.float64)
        x = np.linspace(0, 2 * np.pi, d)
        for j in range(dm):
            X[:, j] = np.sin(x * (j + 1))
        mat = np.dot(X, X.T)
        np.fill_diagonal(mat, np.diag(mat) + 3.1)

        # Try to recover the structure
        rs = np.random.RandomState(5681933)
        rslt = cov_nearest_factor_homog(mat, dm, rng=rs)
        mat1 = rslt.to_matrix()

        assert_allclose(mat, mat1, rtol=0.25, atol=1e-3)

    @pytest.mark.parametrize("dm", [1, 2])
    def test_cov_nearest_factor_homog_sparse(self, dm):
        # Check that dense and sparse inputs give the same result

        d = 100

        # Construct a test matrix with exact factor structure
        X = np.zeros((d, dm), dtype=np.float64)
        x = np.linspace(0, 2 * np.pi, d)
        for j in range(dm):
            X[:, j] = np.sin(x * (j + 1))
        mat = np.dot(X, X.T)
        np.fill_diagonal(mat, np.diag(mat) + 3.1)

        # Fit to dense
        rs = np.random.RandomState(5681931)
        rslt = cov_nearest_factor_homog(mat, dm, rng=rs)
        mat1 = rslt.to_matrix()

        # Fit to sparse
        rs = np.random.RandomState(5681931)
        smat = sparse.csr_array(mat)
        rslt = cov_nearest_factor_homog(smat, dm, rng=rs)
        mat2 = rslt.to_matrix()

        assert_allclose(mat1, mat2, rtol=0.25, atol=1e-3)

    def test_corr_thresholded_default_minabs(self):
        # Rows with correlations of exactly 0 and +-1, so that the result
        # does not depend on where the default threshold lies in (0, 1)
        c1 = np.array([1.0, -1, 1, -1, 1, -1, 1, -1])
        c2 = np.array([1.0, 1, -1, -1, 1, 1, -1, -1])
        data = np.vstack([c1, c2, 3 * c1 + 5, -2 * c2])
        expected = np.corrcoef(data)
        expected *= np.abs(expected) > 0.5
        with pytest.warns(FutureWarning, match="default value of minabs"):
            tcor = corr_thresholded(data)
        assert_allclose(tcor.toarray(), expected, rtol=1e-13)
        assert tcor.nnz == 8

    def test_corr_thresholded_default_minabs_changes(self, recwarn):
        # The default threshold is 1 / n, with n = 100 observations (the
        # columns of data), and changes to 1 / sqrt(n) in statsmodels 0.18.0.
        # The two thresholds keep different correlations here.
        rng = np.random.default_rng(5681942)
        data = rng.standard_normal((8, 100))
        corr = np.corrcoef(data)
        current = corr * (np.abs(corr) >= 0.01)
        future = corr * (np.abs(corr) >= 0.1)
        assert np.count_nonzero(current) > np.count_nonzero(future)
        with pytest.warns(FutureWarning, match=r"from 1 / n to 1 / sqrt\(n\)"):
            tcor = corr_thresholded(data)
        assert_allclose(tcor.toarray(), current, rtol=1e-12)
        # the future default, passed explicitly, does not warn
        recwarn.clear()
        tcor = corr_thresholded(data, minabs=1 / np.sqrt(100))
        assert_allclose(tcor.toarray(), future, rtol=1e-12)
        assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]

    def test_corr_thresholded(self):

        rs = np.random.RandomState(5681933)
        X = rs.normal(size=(2000, 10))
        tcor = corr_thresholded(X, 0.2, max_elt=4e6)

        fcor = np.corrcoef(X)
        fcor *= np.abs(fcor) >= 0.2

        assert_allclose(tcor.todense(), fcor, rtol=0.25, atol=1e-3)


@pytest.mark.parametrize("use_sparse", [False, True])
@pytest.mark.parametrize(
    "rank, noise, first_row",
    [
        (
            1,
            0.8686818430532447,
            [
                1.1404778206158828,
                0.56503759907924422,
                -0.17488228981311343,
                0.45532053570614212,
                0.35029199933495608,
            ],
        ),
        (
            2,
            0.50489485183262151,
            [
                1.3542527730728264,
                0.60561604212987807,
                0.43788360016288674,
                0.67302653358813236,
                0.14190691494985647,
            ],
        ),
    ],
)
@pytest.mark.parametrize("units", [1e-3, 1, 1e3, 1e4])
def test_cov_nearest_factor_homog_r(units, rank, noise, first_row, use_sparse):
    # The closed form of probabilistic PCA (Tipping and Bishop 1999) with R
    # prcomp: k is the mean of the discarded eigenvalues
    # > pc <- prcomp(d[c("y1", "y2", "y3", "x1", "x2")])
    # > s2 <- mean(pc$sdev[-seq_len(k)]^2)
    # > load <- pc$rotation[, 1:k] %*% diag(sqrt(pc$sdev[1:k]^2 - s2), k)
    # > tcrossprod(load) + s2 * diag(5)
    data = pd.read_csv(Path(__file__).parent / "results" / "covariance_tools_data.csv")
    cov = np.cov(data[["y1", "y2", "y3", "x1", "x2"]].to_numpy().T) * units**2
    if use_sparse:
        cov = sparse.csr_array(cov)
    res = cov_nearest_factor_homog(cov, rank, rng=np.random.default_rng(0))
    assert_allclose(res.diag, np.full(5, noise * units**2), rtol=1e-10)
    assert_allclose(res.to_matrix()[0], np.multiply(first_row, units**2), rtol=1e-10)


@pytest.mark.parametrize(
    "cov, noise",
    [
        # the unrestricted k is negative, k is kept positive
        (np.diag([5.0, 1, -2, -3]), 5 * np.finfo(np.float64).eps),
        # k is equal to the leading singular value
        (2 * np.eye(5), 2.0),
    ],
)
def test_cov_nearest_factor_homog_bounds(cov, noise):
    res = cov_nearest_factor_homog(cov, 1, rng=np.random.default_rng(0))
    assert_allclose(res.diag, noise, rtol=1e-12)
    assert np.all(np.isfinite(res.to_matrix()))
