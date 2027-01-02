"""
Tests of the skew t distribution of Azzalini and Capitanio (2003)
"""

import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_, assert_allclose
import pytest
from scipy import integrate, special, stats

from statsmodels.datasets import macrodata
from statsmodels.distributions.skewt import ACSkewT_gen, acskewt

SKEWT = ACSkewT_gen()
# see results/generate_results_distributions.R
RESULTS_R = json.loads(
    (Path(__file__).parent / "results" / "results_distributions_r.json").read_text()
)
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
    assert np.isnan(SKEWT.support(df, alpha)).all()
    with pytest.raises(ValueError, match="Domain error"):
        SKEWT.rvs(df, alpha, random_state=np.random.default_rng(0))


def test_instance():
    # The instance in the pattern of scipy.stats, which freezes like them
    assert isinstance(acskewt, ACSkewT_gen)
    assert acskewt.name == "acskewt"
    assert acskewt.shapes == "df, alpha"
    assert_allclose(acskewt.pdf(X, 5.0, 3.0), skewt_pdf(X, 5.0, 3.0), rtol=1e-13)
    frozen = acskewt(5.0, 3.0, loc=1.0, scale=2.0)
    assert frozen.dist.name == "acskewt"
    expected = skewt_pdf((X - 1) / 2, 5.0, 3.0) / 2
    assert_allclose(frozen.pdf(X), expected, rtol=1e-13)
    assert_allclose(frozen.cdf(1.0), skewt_cdf0(3.0), rtol=1e-10)


def test_skewt():
    skewt = ACSkewT_gen()
    x = [-2, -1, -0.5, 0, 1, 2]
    # noquote(sprintf("%.15e,", dst(c(-2,-1, -0.5,0,1,2), shape=10)))
    # default in R:sn is df=inf
    pdf_r = np.array(
        [
            2.973416551551523e-90,
            3.687562713971017e-24,
            2.018401586422970e-07,
            3.989422804014327e-01,
            4.839414490382867e-01,
            1.079819330263761e-01,
        ]
    )
    pdf_st = skewt.pdf(x, 1000000, 10)
    # R's values are for df = inf: with df = 1e6 the relative difference
    # reaches 4% at -2
    assert_allclose(pdf_st, pdf_r, rtol=1e-1)
    # atol: the absolute difference too, as for the cdf below
    assert_allclose(pdf_st, pdf_r, rtol=0, atol=1e-6)

    # noquote(sprintf("%.15e,", pst(c(-2,-1, -0.5,0,1,2), shape=10)))
    cdf_r = np.array(
        [
            0.000000000000000e00,
            0.000000000000000e00,
            3.729478836866917e-09,
            3.172551743055357e-02,
            6.826894921370859e-01,
            9.544997361036416e-01,
        ]
    )
    with np.errstate(over="ignore"):
        # The t pdf of scipy 1.8 overflows to a pdf of 0 for large |x| in the
        # integration when df is large
        cdf_st = skewt.cdf(x, 1000000, 10)
    # atol: R gives 0 at -2 and -1, where the skew normal cdf is 1.5e-92 and
    # 3.6e-26
    assert_allclose(cdf_st, cdf_r, rtol=0, atol=1e-6)
    # Relative to scipy's skew normal, which has these tail values
    assert_allclose(cdf_st, stats.skewnorm.cdf(x, 10), rtol=1e-1)

    # noquote(sprintf("%.15e,", dst(c(-2,-1, -0.5,0,1,2), shape=10, df=5)))
    pdf_r = np.array(
        [
            2.185448836190663e-07,
            1.272381597868587e-05,
            5.746937644959992e-04,
            3.796066898224945e-01,
            4.393468708859825e-01,
            1.301804021075493e-01,
        ]
    )
    pdf_st = skewt.pdf(x, 5, 10)  # args = (df, alpha)
    assert_(np.allclose(pdf_st, pdf_r, rtol=1e-13, atol=1e-25))

    # noquote(sprintf("%.15e,", pst(c(-2,-1, -0.5,0,1,2), shape=10, df=5)))
    cdf_r = np.array(
        [
            8.822783669199699e-08,
            2.638467463775795e-06,
            6.573106017198583e-05,
            3.172551743055352e-02,
            6.367851708183412e-01,
            8.980606093979784e-01,
        ]
    )
    cdf_st = skewt.cdf(x, 5, 10)  # args = (df, alpha)
    assert_(np.allclose(cdf_st, cdf_r, rtol=1e-10, atol=0))

    # noquote(sprintf("%.15e,", dst(c(-2,-1, -0.5,0,1,2), shape=10, df=1)))
    pdf_r = np.array(
        [
            3.941955996757291e-04,
            1.568067236862745e-03,
            6.136996029432048e-03,
            3.183098861837907e-01,
            3.167418189469279e-01,
            1.269297588738406e-01,
        ]
    )
    pdf_st = skewt.pdf(x, 1, 10)  # args = (df, alpha) = (1, 10))
    assert_(np.allclose(pdf_st, pdf_r, rtol=1e-13, atol=1e-25))

    # noquote(sprintf("%.15e,", pst(c(-2,-1, -0.5,0,1,2), shape=10, df=1)))
    cdf_r = np.array(
        [
            7.893671370544414e-04,
            1.575817262600422e-03,
            3.128720749105560e-03,
            3.172551743055351e-02,
            5.015758172626005e-01,
            7.056221318361879e-01,
        ]
    )
    cdf_st = skewt.cdf(x, 1, 10)  # args = (df, alpha) = (1, 10)
    assert_(np.allclose(cdf_st, cdf_r, rtol=1e-13, atol=1e-25))


def test_acskewt_frozen():
    # Freezing raised TypeError: __init__ did not take the keywords of
    # rv_continuous.__init__ with which scipy creates the frozen copy
    dist = ACSkewT_gen()
    df, alpha, loc, scale = 5.0, 3.0, 1.0, 2.0
    frozen = dist(df, alpha, loc=loc, scale=scale)
    assert frozen.dist.name == "Skew T distribution"
    assert frozen.dist.shapes == "df, alpha"
    # the frozen copy keeps the keywords of the instance
    assert ACSkewT_gen(name="acskewt")(df, alpha).dist.name == "acskewt"
    assert ACSkewT_gen(xtol=1e-6)(df, alpha).dist.xtol == 1e-6
    # loc + scale * Z with Z skew t
    x = np.array([-1.0, 0.5, 2.0, 4.0])
    z = (x - loc) / scale
    assert_allclose(frozen.pdf(x), dist.pdf(z, df, alpha) / scale, rtol=1e-13)
    assert_allclose(frozen.cdf(x), dist.cdf(z, df, alpha), rtol=1e-10)
    draws = frozen.rvs(size=10, random_state=np.random.default_rng(0))
    rng = np.random.default_rng(0)
    expected = loc + scale * dist.rvs(df, alpha, size=10, random_state=rng)
    assert_allclose(draws, expected, rtol=1e-13)
    # alpha = 0 is Student's t
    assert_allclose(dist(df, 0.0).pdf(x), stats.t(df).pdf(x), rtol=1e-13)


def test_acskewt_rvs():
    # _rvs did not take the size and random_state keywords: rvs raised
    # TypeError with scipy >= 1.9, and warned and ignored random_state before
    df, alpha, nobs = 10.0, 5.0, 4000
    dist = ACSkewT_gen()
    draws = dist.rvs(df, alpha, size=nobs, random_state=np.random.default_rng(0))
    assert draws.shape == (nobs,)
    # Mean and variance of the skew t of Azzalini and Capitanio (2003)
    delta = alpha / np.sqrt(1 + alpha**2)
    log_ratio = special.gammaln((df - 1) / 2) - special.gammaln(df / 2)
    mean = delta * np.sqrt(df / np.pi) * np.exp(log_ratio)
    var = df / (df - 2) - mean**2
    assert abs(draws.mean() - mean) < 4 * np.sqrt(var / nobs)
    assert_allclose(draws.var(), var, rtol=0.1)
    again = dist.rvs(df, alpha, size=nobs, random_state=np.random.default_rng(0))
    assert_allclose(again, draws, rtol=1e-15)


def _acskewt_raw_moment(order, df, alpha):
    # moment by numerical integration of the pdf, split at 0 for accuracy
    dist = ACSkewT_gen()

    def func(x):
        return x**order * dist.pdf(x, df, alpha)

    kwds = {"epsabs": 0, "epsrel": 1e-11, "limit": 200}
    lower = integrate.quad(func, -np.inf, 0, **kwds)[0]
    return lower + integrate.quad(func, 0, np.inf, **kwds)[0]


@pytest.mark.parametrize("df, alpha", [(10.0, 5.0), (6.5, -2.0), (30.0, 0.5)])
def test_acskewt_stats(df, alpha):
    # stats, mean, var and moment integrated the pdf with 1-element arrays
    # for the shapes: TypeError with numpy 2.5, DeprecationWarning before
    dist = ACSkewT_gen()
    m1, m2, m3, m4, m5 = (_acskewt_raw_moment(k, df, alpha) for k in range(1, 6))
    var = m2 - m1**2
    skew = (m3 - 3 * m1 * var - m1**3) / var**1.5
    kurt = (m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4) / var**2 - 3
    res = dist.stats(df, alpha, moments="mvsk")
    assert_allclose(res, [m1, var, skew, kurt], rtol=1e-8)
    # Mean and variance in closed form, Azzalini and Capitanio (2003)
    delta = alpha / np.sqrt(1 + alpha**2)
    log_ratio = special.gammaln((df - 1) / 2) - special.gammaln(df / 2)
    mean = delta * np.sqrt(df / np.pi) * np.exp(log_ratio)
    assert_allclose(dist.mean(df, alpha), mean, rtol=1e-10)
    assert_allclose(dist.var(df, alpha), df / (df - 2) - mean**2, rtol=1e-10)
    assert_allclose(dist.std(df, alpha), np.sqrt(var), rtol=1e-8)
    assert_allclose(dist.moment(5, df, alpha), m5, rtol=1e-8)
    # location and scale
    res = dist.stats(df, alpha, loc=1.5, scale=2.0, moments="mvsk")
    assert_allclose(res, [1.5 + 2 * m1, 4 * var, skew, kurt], rtol=1e-8)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("df", [1.0, 2.0, 3.0, 4.0, 4.5, 12.0])
def test_acskewt_stats_symmetric(df):
    # alpha = 0 is Student's t. With an integer df, where moments are not
    # finite, the computation must not warn
    res = ACSkewT_gen().stats(df, 0.0, moments="mvsk")
    expected = list(stats.t.stats(df, moments="mvsk"))
    if df <= 1:
        # scipy reports an infinite mean, which is undefined here
        expected[0] = np.nan
    assert_allclose(res, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize(
    "df, finite",
    [
        (0.8, [False, False, False, False]),
        (1.0, [False, False, False, False]),
        (1.5, [True, False, False, False]),
        (2.0, [True, False, False, False]),
        (2.5, [True, True, False, False]),
        (3.0, [True, True, False, False]),
        (3.5, [True, True, True, False]),
        (4.0, [True, True, True, False]),
    ],
)
def test_acskewt_stats_heavy_tails(df, finite):
    # The moments of order k exist for df > k only: the mean is undefined for
    # df <= 1, the variance infinite for df <= 2, the skewness undefined for
    # df <= 3 and the kurtosis infinite for 2 < df <= 4
    # numpy division, which gives inf at an integer df instead of raising
    df = np.float64(df)
    alpha = 2.0
    delta = alpha / np.sqrt(1 + alpha**2)
    log_ratio = special.gammaln((df - 1) / 2) - special.gammaln(df / 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        # Raw moments of Azzalini and Capitanio (2003)
        m1 = delta * np.sqrt(df / np.pi) * np.exp(log_ratio)
        m2 = df / (df - 2)
        m3 = m1 * (3 - delta**2) * df / (df - 3)
        var = m2 - m1**2
        skew = (m3 - 3 * m1 * var - m1**3) / var**1.5
    not_finite = [np.nan, np.inf if df > 1 else np.nan, np.nan]
    not_finite.append(np.inf if df > 2 else np.nan)
    expected = np.where(finite, [m1, var, skew, np.nan], not_finite)
    dist = ACSkewT_gen()
    res = dist.stats(df, alpha, moments="mvsk")
    assert_allclose(res, expected, rtol=1e-12)


def test_acskewt_moment_heavy_tails():
    # Raw moments of order above 4 for df <= order: infinite for even and
    # undefined for odd order
    dist = ACSkewT_gen()
    assert np.isnan(dist.moment(5, 4.5, 2.0))
    assert np.isposinf(dist.moment(6, 5.5, 2.0))


def test_acskewt_fit():
    # fit started from method of moments estimates of loc and scale through
    # stats, which raised TypeError with numpy 2.5
    dist = ACSkewT_gen()
    params = (6.0, 3.0, 1.0, 2.0)
    data = dist.rvs(*params, size=1000, random_state=np.random.default_rng(0))
    res = dist.fit(data)
    # The estimate is a better fit than the true parameters, and close to
    # them for this sample size (6.24, 3.03, 0.99, 1.99)
    assert dist.nnlf(res, data) <= dist.nnlf(params, data)
    assert_allclose(res, params, rtol=0.25)


@pytest.mark.parametrize("case", RESULTS_R["skewt"]["cases"])
def test_acskewt_r(case):
    # R sn: dst, pst, qst, st.cumulants
    loc, scale = RESULTS_R["skewt"]["loc"], RESULTS_R["skewt"]["scale"]
    args = (case["df"], case["alpha"], loc, scale)
    assert_allclose(acskewt.pdf(case["x"], *args), case["pdf"], rtol=1e-12)
    # atol: pst has the cdf as the difference of the cdf at loc and an integral,
    # unless df is a small integer
    assert_allclose(acskewt.cdf(case["x"], *args), case["cdf"], rtol=1e-10, atol=1e-11)
    # qst inverts that cdf. The error of the cdf matters most for p = 0.001
    p = np.array(case["p"])
    assert_allclose(acskewt.ppf(p, *args), case["ppf"], rtol=1e-8)
    assert_allclose(acskewt.isf(1 - p[-1], *args), case["ppf"][-1], rtol=1e-8)
    if case["df"] > 4:
        # third and fourth cumulant from skewness and excess kurtosis
        mean, var, skew, kurt = acskewt.stats(*args, moments="mvsk")
        cumulants = [mean, var, skew * var**1.5, kurt * var**2]
        assert_allclose(cumulants, case["cumulants"], rtol=1e-12)


def test_acskewt_pdf_large_df_r():
    res = RESULTS_R["skewt"]
    assert_allclose(acskewt.pdf(res["x_large"], 1e6, 10), res["pdf_large"], rtol=1e-10)


@pytest.mark.parametrize("res", RESULTS_R["skewt_fit"], ids=lambda res: res["name"])
def test_acskewt_fit_r(res):
    # R sn: st.mple without penalty
    data = 100 * np.diff(np.log(macrodata.load_pandas().data[res["name"]].to_numpy()))
    assert_allclose(-acskewt.nnlf(res["params"], data), res["llf"], rtol=1e-12)
    # the likelihood is flat, the default simplex search of scipy stops at a
    # relative distance of about 1e-5
    params = acskewt.fit(data)
    assert_allclose(params, res["params"], rtol=1e-3)
    assert_allclose(-acskewt.nnlf(params, data), res["llf"], rtol=1e-9)
