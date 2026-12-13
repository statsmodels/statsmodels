"""
Tests of the studentized maximum modulus distribution of
statsmodels.stats._dunnett_t3

Dunnett's T3 test itself is tested through MultiComparison.dunnett_t3 in
test_multicomp.py.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest
from scipy import stats

from statsmodels.stats._dunnett_t3 import _smm_ppf, _smm_sf

# R 4.5.3, studentized maximum modulus survival function by integration
# psmm_sf <- function(q, k, df) {
#   tail <- function(s) -expm1(k * log1p(-2 * pnorm(q * s, lower.tail = FALSE)))
#   f <- function(s) tail(s) * dchisq(df * s^2, df) * 2 * df * s
#   integrate(f, 0, Inf, rel.tol = 1e-13, subdivisions = 1000L)$value
# }
# for (df in c(2, 5, 30, 300, 5000)) for (q in c(1.5, 4)) for (k in c(3, 21))
#   cat(sprintf("%g %g %g %.15g\n", q, k, df, psmm_sf(q, k, df)))
smm_sf_r = [
    (1.5, 3, 2, 0.508810867799348),
    (1.5, 21, 2, 0.846709245672448),
    (4, 3, 2, 0.117766849906116),
    (4, 21, 2, 0.261671024330229),
    (1.5, 3, 5, 0.431129024650245),
    (1.5, 21, 5, 0.878607390565468),
    (4, 3, 5, 0.027143612822165),
    (4, 21, 5, 0.104411622893358),
    (1.5, 3, 30, 0.366070706664739),
    (1.5, 21, 30, 0.931414448492557),
    (4, 3, 30, 0.0011416160848127),
    (4, 21, 30, 0.00776118838471536),
    (1.5, 3, 300, 0.351377929932101),
    (1.5, 21, 300, 0.948625408146656),
    (4, 3, 300, 0.000239490720530816),
    (4, 21, 300, 0.00167458420323826),
    (1.5, 3, 5000, 0.349773087975445),
    (1.5, 21, 5000, 0.950670939209224),
    (4, 3, 5000, 0.000192758805816826),
    (4, 21, 5000, 0.00134850917116419),
]


@pytest.mark.parametrize("q, k, df, expected", smm_sf_r)
def test_smm_sf_r(q, k, df, expected):
    assert_allclose(_smm_sf(q, k, df), expected, rtol=1e-9)


# R 4.5.3, psmm_sf as above, but the integral is split at
# c(0, 1e-8, 1e-4, 0.01, 1 / q * c(0.1, 1, 3, 10), 0.5, 1, 2, 10, Inf)
# for small df, many comparisons and far tails
smm_sf_r_extreme = [
    (0.5, 190, 1.05, 0.999999780360526),
    (3, 45, 1.5, 0.528472790751412),
    (10, 45, 3, 0.0213717061986633),
    (30, 3, 8.3, 2.71702731787374e-09),
    (2, 190, 50, 0.995802671507413),
]


@pytest.mark.parametrize("q, k, df, expected", smm_sf_r_extreme)
def test_smm_sf_r_extreme(q, k, df, expected):
    assert_allclose(_smm_sf(q, k, df), expected, rtol=1e-10)


def test_smm_sf_vectorized():
    q, k, df, expected = (np.array(col) for col in zip(*smm_sf_r, strict=True))
    for k_ in (3, 21):
        mask = k == k_
        res = _smm_sf(q[mask].reshape(2, -1), k_, df[mask].reshape(2, -1))
        assert res.shape == (2, mask.sum() // 2)
        assert_allclose(res.ravel(), expected[mask], rtol=1e-9)


# R 4.5.3, mvtnorm 1.4.2, multivariate t with uncorrelated components
# pmvt(lower = rep(-q, k), upper = rep(q, k), df = df, corr = diag(k),
#      algorithm = GenzBretz(maxpts = 2e6, abseps = 1e-9, releps = 0))
smm_cdf_pmvt = [
    (2.5, 3, 10, 0.9136858617),
    (3.0, 6, 5, 0.8713328011),
    (2.0, 1, 7, 0.9143806714),
    (3.5, 10, 20, 0.9787528378),
    (4.2, 15, 3, 0.8583708778),
]


@pytest.mark.parametrize("q, k, df, cdf", smm_cdf_pmvt)
def test_smm_sf_pmvt(q, k, df, cdf):
    assert_allclose(1 - _smm_sf(q, k, df), cdf, atol=1e-6)


def test_smm_special_cases():
    q = np.array([0.5, 2.0, 5.0, 9.0])
    df = np.array([3.0, 12.7, 40.0, 1000.0])
    # one variable is the absolute value of a t random variable
    assert_allclose(_smm_sf(q, 1, df), 2 * stats.t.sf(q, df), rtol=1e-9)
    # infinite df, independent standard normal variables
    expected = (1 - 2 * stats.norm.sf(q)) ** 4
    assert_allclose(1 - _smm_sf(q, 4, np.inf), expected, rtol=1e-12)
    # in the extreme tail the Bonferroni bound is tight
    assert_allclose(_smm_sf(8.0, 21, 5000), 21 * 2 * stats.t.sf(8.0, 5000), rtol=1e-6)
    assert_equal(_smm_sf(0.0, 3, 10), 1.0)
    assert np.isnan(_smm_sf(np.nan, 3, 10))
    # quantile function inverts the survival function
    qcrit = _smm_ppf(0.95, 6, df)
    assert_allclose(_smm_sf(qcrit, 6, df), 0.05, rtol=1e-8)
    assert_allclose(_smm_ppf(0.95, 1, df), stats.t.isf(0.025, df), rtol=1e-12)
    # for very large df the difference to the infinite df case is of order
    # 1 / df
    q_large = np.array([1.0, 2.5, 4.0])
    for df_large in (1e10, 1e14):
        assert_allclose(
            _smm_sf(q_large, 6, df_large), _smm_sf(q_large, 6, np.inf), rtol=1e-8
        )
    # infinite df, quantile of the maximum of independent normal variables
    expected = stats.norm.isf((1 - 0.95 ** (1 / 4)) / 2)
    assert_allclose(_smm_ppf(0.95, 4, np.inf), expected, rtol=1e-12)
    df_special = np.array([np.inf, np.nan, 1.05, 2.5])
    qcrit = _smm_ppf(0.99, 190, df_special)
    assert np.isnan(qcrit[1])
    assert_allclose(_smm_sf(qcrit, 190, df_special), [0.01, np.nan, 0.01, 0.01], rtol=1e-8)


def test_smm_sf_infinite_quantile():
    # nothing is above an infinite quantile, and no warning is raised
    df = np.array([3.0, 12.7, np.inf, np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _smm_sf(np.inf, 4, df)
    assert_equal(res, [0.0, 0.0, 0.0, np.nan])


def test_smm_ppf_vectorized():
    # the quantile of an element does not depend on the other elements
    df = np.array([1.5, 4.0, 12.7, 50.0, 1000.0, 1e6, np.inf])
    res = _smm_ppf(0.95, 45, df)
    expected = [_smm_ppf(0.95, 45, d) for d in df]
    assert_allclose(res, expected, rtol=1e-12)
    assert_allclose(_smm_sf(res, 45, df), 0.05, rtol=1e-8)
