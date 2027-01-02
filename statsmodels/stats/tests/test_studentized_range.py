"""Tests of the studentized range functions used by the Tukey HSD comparisons"""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest
from scipy import stats
from scipy.special import ndtr

from statsmodels.stats._studentized_range import (
    _studentized_range_isf,
    _studentized_range_sf,
)
from statsmodels.stats.multicomp import pairwise_tukeyhsd


def _legendre(lower, upper, n_intervals):
    """Nodes and weights of a composite Gauss-Legendre rule"""
    x, w = np.polynomial.legendre.leggauss(30)
    edges = np.linspace(lower, upper, n_intervals + 1)
    half = np.diff(edges)[:, None] / 2
    return (edges[:-1, None] + half * (1 + x)).ravel(), (half * w).ravel()


def _sf_double_integral(q, k, df):
    """
    Survival function from its definition as a double integral

    The outer integral is over the scale s, with ``df * s**2`` chi-square
    distributed. The inner integral is over the smallest z of the k standard
    normal variables: the other k - 1 are all larger than z, but not all of
    them are smaller than z + q * s.
    """
    s, s_weights = _legendre(0, 1 + 14 / np.sqrt(2 * df), 60)
    s_weights = s_weights * 2 * df * s * stats.chi2.pdf(df * s**2, df)
    r = q * s[:, None]
    # shifted so that the nodes cover the integrand for each r
    x, x_weights = _legendre(0, 1, 20)
    lower = -r / 2 - 10
    z = lower + (9 - lower) * x
    larger = ndtr(-z)
    with np.errstate(divide="ignore"):
        # not within is 1 if r is so small that z + r equals z
        not_within = -np.expm1((k - 1) * np.log1p(-ndtr(-z - r) / larger))
    inner = np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi) * larger ** (k - 1) * not_within
    return s_weights @ (k * (9 - lower[:, 0]) * (inner @ x_weights))


@pytest.mark.parametrize(
    "q, k, df",
    [
        (0.5, 3, 20),
        (3.5, 2, 5),
        (4.5, 4, 30),
        (60, 3, 3),
        (6, 10, 1000),
        (5, 40, 75),
        (6, 300, 200),
        # p-values from 1e-10 to 1e-37, scipy returns 0 or only noise
        (15, 4, 30),
        (20, 3, 60),
        (25, 3, 147),
    ],
)
def test_sf_double_integral(q, k, df):
    expected = _sf_double_integral(q, k, df)
    assert_allclose(_studentized_range_sf(q, k, df), expected, rtol=1e-10)


def test_isf_r():
    # The columns are p, k, df and qtukey(p, k, df) from R, rounded to 7 digits
    path = Path(__file__).resolve().parent / "results" / "bootleg.csv"
    data = np.genfromtxt(path, delimiter=",")
    data = data[np.isfinite(data).all(axis=1)][::50]
    for p, k, df, q in data:
        assert_allclose(_studentized_range_isf(1 - p, int(k), df), q, rtol=1e-5)
        assert_allclose(_studentized_range_sf(q, int(k), df), 1 - p, atol=1e-5)


@pytest.mark.parametrize("p", [1e-12, 0.001, 0.05, 0.5, 0.999])
@pytest.mark.parametrize("k", [2, 5, 50])
def test_isf_inverts_sf(p, k):
    # The quantiles for df=1 are up to 1e13
    df = np.array([1, 2.5, 30, 5000, 90000])
    q = _studentized_range_isf(p, k, df)
    assert_equal(q.shape, df.shape)
    assert_allclose(_studentized_range_sf(q, k, df), p, rtol=1e-8)


def test_same_as_scipy():
    dist = stats.studentized_range
    q = np.array([0, 1, 3.5, np.inf, np.nan, 3.5, 3.5, 3.5, 3.5])
    df = np.array([10, 2, 40, 10, 10, np.nan, 0, 1e5, np.inf])
    actual = _studentized_range_sf(q, 4, df)
    assert_allclose(actual, dist.sf(q, 4, df), rtol=1e-9)
    actual = _studentized_range_isf(0.05, 4, df[2:])
    assert_allclose(actual, dist.ppf(0.95, 4, df[2:]), rtol=1e-9)
    # scalars, invalid number of groups and the limits of the probability
    assert np.ndim(_studentized_range_sf(3.5, 4, 40)) == 0
    assert np.ndim(_studentized_range_isf(0.05, 4, 40)) == 0
    assert_equal(_studentized_range_sf(3.5, 1, 40), np.nan)
    assert_equal(_studentized_range_isf(0.05, 1, 40), np.nan)
    assert_equal(_studentized_range_isf(0.0, 4, 40), np.inf)
    assert_equal(_studentized_range_isf(1.0, 4, 40), 0)


@pytest.mark.parametrize("use_var", ["equal", "unequal"])
def test_tukeyhsd_small_pvalues(use_var):
    # Balanced groups with the same variance, so that the HSD statistic is
    # sqrt(nobs / var) times the mean difference
    nobs = 21
    x = np.linspace(-1, 1, nobs)
    endog = np.concatenate([x, x + 1, x + 4])
    groups = np.repeat(["a", "b", "c"], nobs)
    res = pairwise_tukeyhsd(endog, groups, use_var=use_var)
    # each pair has 2 * (nobs - 1) df with Welch-Satterthwaite
    df = 3 * (nobs - 1) if use_var == "equal" else 2 * (nobs - 1)
    q = np.sqrt(nobs / x.var(ddof=1)) * np.array([1, 4, 3])
    expected = [_sf_double_integral(q_i, 3, df) for q_i in q]
    assert expected[1] < 1e-16
    assert_allclose(res.pvalues, expected, rtol=1e-9)
