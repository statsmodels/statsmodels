"""
Tests of the skew t distribution of Azzalini and Capitanio (2003)
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import integrate, stats

from statsmodels.sandbox.distributions.extras import ACSkewT_gen

SKEWT = ACSkewT_gen()
X = np.array([-3.0, -1.0, -0.2, 0.0, 0.5, 1.5, 4.0])
PARAMS = [(1.0, 10.0), (3.0, -2.0), (5.0, 3.0), (12.5, 0.5)]


def skewt_pdf(x, df, alpha):
    # Density of Azzalini and Capitanio (2003), Section 4
    w = alpha * x * np.sqrt((df + 1) / (x**2 + df))
    return 2 * stats.t.pdf(x, df) * stats.t.cdf(w, df + 1)


def skewt_cdf0(alpha):
    # P(Z <= 0) = P(X <= 0) for X skew normal, 1 / 2 - arctan(alpha) / pi
    return 0.5 - np.arctan(alpha) / np.pi


@pytest.mark.parametrize("df, alpha", PARAMS)
def test_pdf(df, alpha):
    expected = skewt_pdf(X, df, alpha)
    assert_allclose(SKEWT.pdf(X, df, alpha), expected, rtol=1e-13)
    assert_allclose(SKEWT.logpdf(X, df, alpha), np.log(expected), rtol=1e-13)
    pdf = SKEWT.pdf(X, df, alpha, loc=1.0, scale=2.0)
    assert_allclose(pdf, skewt_pdf((X - 1) / 2, df, alpha) / 2, rtol=1e-13)
    # -alpha gives the mirror image
    assert_allclose(SKEWT.pdf(-X, df, -alpha), expected, rtol=1e-13)


@pytest.mark.parametrize("df", [1.0, 4.0, 30.0])
def test_symmetric(df):
    # alpha = 0 is Student's t
    assert_allclose(SKEWT.pdf(X, df, 0.0), stats.t.pdf(X, df), rtol=1e-13)
    assert_allclose(SKEWT.cdf(X, df, 0.0), stats.t.cdf(X, df), rtol=1e-10)


@pytest.mark.parametrize("alpha", [-2.0, 0.5, 3.0])
def test_skewnorm_limit(alpha):
    # The skew normal is the limit for df -> inf, the relative differences
    # are of order 1 / df away from the tails
    x = X[1:6]
    df = 1e7
    assert_allclose(SKEWT.pdf(x, df, alpha), stats.skewnorm.pdf(x, alpha), rtol=1e-5)
    assert_allclose(SKEWT.cdf(x, df, alpha), stats.skewnorm.cdf(x, alpha), rtol=1e-5)


@pytest.mark.parametrize("df, alpha", PARAMS)
def test_cdf(df, alpha):
    cdf0 = skewt_cdf0(alpha)
    assert_allclose(SKEWT.cdf(0.0, df, alpha), cdf0, rtol=1e-10)
    # Numerical integration of the density from 0, where the cdf is known
    kwds = {"args": (df, alpha), "epsabs": 0, "epsrel": 1e-12}
    expected = [cdf0 + integrate.quad(skewt_pdf, 0, xi, **kwds)[0] for xi in X]
    cdf = SKEWT.cdf(X, df, alpha)
    assert_allclose(cdf, expected, rtol=1e-8)
    # The densities for alpha and -alpha add up to twice the t density
    assert_allclose(cdf + SKEWT.cdf(X, df, -alpha), 2 * stats.t.cdf(X, df), rtol=1e-8)
    assert_allclose(SKEWT.sf(X, df, alpha), 1 - cdf, rtol=1e-8)
    assert_allclose(SKEWT.sf(-X, df, -alpha), cdf, rtol=1e-8)
    cdf = SKEWT.cdf(X, df, alpha, loc=1.0, scale=2.0)
    assert_allclose(cdf, SKEWT.cdf((X - 1) / 2, df, alpha), rtol=1e-13)


@pytest.mark.parametrize("df, alpha", [(3.0, -2.0), (5.0, 3.0)])
def test_ppf(df, alpha):
    q = np.array([0.05, 0.9])
    ppf = SKEWT.ppf(q, df, alpha)
    assert_allclose(SKEWT.cdf(ppf, df, alpha), q, rtol=1e-8)
    # -alpha gives the mirror image
    assert_allclose(SKEWT.sf(-ppf, df, -alpha), q, rtol=1e-8)
    # atol: the quantile is 0
    assert_allclose(SKEWT.ppf(skewt_cdf0(alpha), df, alpha), 0.0, atol=1e-8)


def test_rvs():
    # Z = X / sqrt(V / df) with X skew normal and V chi-square(df)
    # independent: the draws are made in this order
    df, alpha, size = 5.0, 3.0, (250, 4)
    rng = np.random.default_rng(0)
    draws = SKEWT.rvs(df, alpha, loc=1.0, scale=2.0, size=size, random_state=rng)
    rng = np.random.default_rng(0)
    v = rng.chisquare(df, size=size)
    x = stats.skewnorm.rvs(alpha, size=size, random_state=rng)
    assert_allclose(draws, 1 + 2 * x / np.sqrt(v / df), rtol=1e-13)
    # The same with a RandomState
    rs = np.random.RandomState(0)
    draws = SKEWT.rvs(df, alpha, size=10, random_state=rs)
    rs = np.random.RandomState(0)
    v = rs.chisquare(df, size=10)
    x = stats.skewnorm.rvs(alpha, size=10, random_state=rs)
    assert_allclose(draws, x / np.sqrt(v / df), rtol=1e-13)


def test_fit():
    params = (6.0, 3.0, 1.0, 2.0)
    data = SKEWT.rvs(*params, size=1000, random_state=np.random.default_rng(0))
    res = SKEWT.fit(data, 5.0, 2.0, loc=0.5, scale=1.5)
    # The estimate is a better fit than the true parameters, and close to
    # them for this sample size (6.24, 3.03, 0.99, 1.99)
    assert SKEWT.nnlf(res, data) <= SKEWT.nnlf(params, data)
    assert_allclose(res, params, rtol=0.25)


@pytest.mark.parametrize("df, alpha", [(0.0, 1.0), (-2.0, 1.0), (5.0, np.nan)])
def test_invalid_parameters(df, alpha):
    # df must be positive and alpha a number
    assert np.isnan(SKEWT.pdf(0.5, df, alpha))
