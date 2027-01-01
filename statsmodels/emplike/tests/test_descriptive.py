import functools
import itertools
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pandas as pd
import pytest
from scipy import optimize, stats
from scipy.spatial import ConvexHull, Delaunay

from statsmodels import option_context
from statsmodels.datasets import star98
from statsmodels.emplike.descriptive import (
    DescStat,
    DescStatMV,
    DescStatUV,
    EmpLikeTestResult,
    _bracket_limit,
    _concordance,
    _corr_start,
    _corr_tilt_start,
    _feasible_means,
    _moment_start,
    _moment_tilt_start,
    _OptFuncts,
)
from statsmodels.tools.sm_exceptions import ConvergenceWarning, LabelMatchingWarning

from .results.el_results import DescStatRes
from .test_regression import el_llr, hull_margin


def el_mean_llr(x, mu):
    """
    -2 log empirical likelihood ratio for the mean (Owen, 2001, ch. 2)

    Written independently of DescStatUV: the Lagrange multiplier solves
    sum(z / (1 + lam * z)) = 0 on the interval where every 1 + lam * z > 0.
    """
    z = x - mu
    lo, hi = -1.0 / z.max(), -1.0 / z.min()
    pad = 1e-10 * (hi - lo)
    lam = optimize.brentq(
        lambda t: np.sum(z / (1 + t * z)), lo + pad, hi - pad, xtol=1e-14
    )
    return 2 * np.sum(np.log1p(lam * z))


def el_mean_ci(x, sig):
    """Empirical likelihood interval for the mean by inverting el_mean_llr"""
    crit = stats.chi2.ppf(1 - sig, 1)
    span = x.max() - x.min()

    def f(mu):
        return el_mean_llr(x, mu) - crit

    lower = optimize.brentq(f, x.min() + 1e-9 * span, x.mean(), xtol=1e-12)
    upper = optimize.brentq(f, x.mean(), x.max() - 1e-9 * span, xtol=1e-12)
    return lower, upper


def weighted_moments(x, w):
    """Mean, variance, skewness and excess kurtosis of x under weights w"""
    mean = np.sum(w * x)
    dev = x - mean
    var = np.sum(w * dev**2)
    skew = np.sum(w * dev**3) / var**1.5
    kurt = np.sum(w * dev**4) / var**2 - 3
    return mean, var, skew, kurt


class GenRes:
    """
    Reads in the data and creates class instance to be tested
    """

    @classmethod
    def setup_class(cls):
        data = star98.load()
        data.exog = np.asarray(data.exog)
        desc_stat_data = data.exog[:50, 5]
        mv_desc_stat_data = data.exog[:50, 5:7]  # mv = multivariate
        cls.res1 = DescStat(desc_stat_data)
        cls.res2 = DescStatRes()
        cls.mvres1 = DescStat(mv_desc_stat_data)


class TestDescriptiveStatistics(GenRes):
    @classmethod
    def setup_class(cls):
        super().setup_class()

    def test_test_mean(self):
        res = self.res1.test_mean(14, result_object=True)
        assert_almost_equal(res[:2], self.res2.test_mean_14, 4)

    def test_test_mean_weights(self):
        assert_almost_equal(
            self.res1.test_mean(14, return_weights=1)[2], self.res2.test_mean_weights, 4
        )

    def test_ci_mean(self):
        assert_almost_equal(self.res1.ci_mean(), self.res2.ci_mean, 4)

    @pytest.mark.parametrize("method", ["gamma", "nested-brent"])
    @pytest.mark.parametrize("sig", [0.05, 0.1])
    def test_ci_mean_methods(self, method, sig):
        ci = self.res1.ci_mean(sig=sig, method=method)
        assert_allclose(ci, el_mean_ci(self.res1.endog, sig), rtol=1e-8)
        if sig == 0.05:
            # Hansen's MATLAB package, see DescStatRes
            assert_allclose(ci, self.res2.ci_mean, rtol=1e-6)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_test_var(self):
        res = self.res1.test_var(3, result_object=True)
        assert_almost_equal(res[:2], self.res2.test_var_3, 4)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_test_var_weights(self):
        assert_almost_equal(
            self.res1.test_var(3, return_weights=1)[2], self.res2.test_var_weights, 4
        )

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_ci_var(self):
        assert_almost_equal(self.res1.ci_var(), self.res2.ci_var, 4)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_ci_var_bounds(self):
        # Skewed data whose empirical likelihood interval reaches beyond both
        # normal-theory default bounds, so the bounds must be given.
        x = np.random.default_rng(3).lognormal(0, 1, 40)
        uv = DescStat(x)
        sig = 0.1
        ci = uv.ci_var(lower_bound=0.1 * x.var(), upper_bound=8 * x.var(), sig=sig)
        assert ci[0] < x.var() < ci[1]
        for limit in ci:
            res = uv.test_var(limit, result_object=True)
            # the limit solves llr = chi2 critical value ...
            assert_allclose(res.llr, stats.chi2.ppf(1 - sig, 1), rtol=1e-6)
            # ... and is the variance of the reweighted data
            assert_allclose(res.weights.sum(), 1, rtol=1e-8)
            assert_allclose(weighted_moments(x, res.weights)[1], limit, rtol=1e-7)

    def test_mv_test_mean(self):
        assert_almost_equal(
            self.mvres1.mv_test_mean(np.array([14, 56]), result_object=True)[:2],
            self.res2.mv_test_mean,
            4,
        )

    def test_mv_test_mean_weights(self):
        assert_almost_equal(
            self.mvres1.mv_test_mean(np.array([14, 56]), return_weights=1)[2],
            self.res2.mv_test_mean_wts,
            4,
        )

    @pytest.mark.parametrize(
        "mu_array",
        [[14, 56], (14.0, 56.0), pd.Series([14.0, 56.0]), np.array([[14], [56]])],
        ids=["list", "tuple", "series", "column"],
    )
    def test_mv_test_mean_array_like(self, mu_array):
        res = self.mvres1.mv_test_mean(mu_array, result_object=True)
        assert_allclose(res[:2], self.res2.mv_test_mean, rtol=1e-5)

    @pytest.mark.parametrize("mu_array", [[14.0], [14.0, 56.0, 1.0]])
    def test_mv_test_mean_wrong_length(self, mu_array):
        with pytest.raises(ValueError, match="same number of elements"):
            self.mvres1.mv_test_mean(mu_array, result_object=True)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_test_skew(self):
        res = self.res1.test_skew(0, result_object=True)
        assert_almost_equal(res[:2], self.res2.test_skew, 4)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_ci_skew(self):
        # This will be tested in a round about way since MATLAB fails when
        # computing CI with multiple nuisance parameters.  The process is:
        #
        # (1) Get CI for skewness from ci.skew()
        # (2) In MATLAB test the hypotheis that skew=results of test_skew.
        # (3) If p-value approx .05, test confirmed
        skew_ci = self.res1.ci_skew()
        lower_lim = skew_ci[0]
        upper_lim = skew_ci[1]
        ul_pval = self.res1.test_skew(lower_lim, result_object=True).pvalue
        ll_pval = self.res1.test_skew(upper_lim, result_object=True).pvalue
        assert_almost_equal(ul_pval, 0.050000, 4)
        assert_almost_equal(ll_pval, 0.050000, 4)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_ci_skew_bounds(self):
        sig = 0.1
        ci = self.res1.ci_skew(sig=sig, upper_bound=0.2, lower_bound=-0.9)
        x = self.res1.endog
        for limit in ci:
            res = self.res1.test_skew(limit, result_object=True)
            assert_allclose(res.llr, stats.chi2.ppf(1 - sig, 1), rtol=1e-6)
            # the limit is the skewness of the reweighted data
            assert_allclose(weighted_moments(x, res.weights)[2], limit, rtol=1e-6)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_ci_skew_weights(self):
        assert_almost_equal(
            self.res1.test_skew(0, return_weights=1)[2], self.res2.test_skew_wts, 4
        )

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_test_kurt(self):
        res = self.res1.test_kurt(0, result_object=True)
        assert_almost_equal(res[:2], self.res2.test_kurt_0, 4)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_ci_kurt(self):
        # Same strategy for skewness CI
        kurt_ci = self.res1.ci_kurt(upper_bound=0.5, lower_bound=-1.5)
        lower_lim = kurt_ci[0]
        upper_lim = kurt_ci[1]
        ul_pval = self.res1.test_kurt(upper_lim, result_object=True).pvalue
        ll_pval = self.res1.test_kurt(lower_lim, result_object=True).pvalue
        assert_almost_equal(ul_pval, 0.050000, 4)
        assert_almost_equal(ll_pval, 0.050000, 4)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_ci_kurt_default_bounds(self):
        ci = self.res1.ci_kurt()
        x = self.res1.endog
        for limit in ci:
            res = self.res1.test_kurt(limit, result_object=True)
            assert_allclose(res.llr, stats.chi2.ppf(0.95, 1), rtol=1e-6)
            # the limit is the excess kurtosis of the reweighted data
            assert_allclose(weighted_moments(x, res.weights)[3], limit, rtol=1e-6)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_joint_skew_kurt(self):
        assert_almost_equal(
            self.res1.test_joint_skew_kurt(0, 0, result_object=True)[:2],
            self.res2.test_joint_skew_kurt,
            4,
        )

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_test_corr(self):
        res = self.mvres1.test_corr(0.5, result_object=True)
        assert_almost_equal(res[:2], self.res2.test_corr, 4)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_ci_corr(self):
        corr_ci = self.mvres1.ci_corr()
        lower_lim = corr_ci[0]
        upper_lim = corr_ci[1]
        ul_pval = self.mvres1.test_corr(upper_lim, result_object=True).pvalue
        ll_pval = self.mvres1.test_corr(lower_lim, result_object=True).pvalue
        assert_almost_equal(ul_pval, 0.050000, 4)
        assert_almost_equal(ll_pval, 0.050000, 4)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_ci_corr_bounds(self):
        sig = 0.1
        ci = self.mvres1.ci_corr(sig=sig, upper_bound=0.67, lower_bound=0.25)
        x = self.mvres1.endog
        for limit in ci:
            res = self.mvres1.test_corr(limit, result_object=True)
            assert_allclose(res.pvalue, sig, rtol=1e-5)
            # the limit is the correlation of the reweighted data
            w = res.weights
            dev = x - w @ x
            cov = (w * dev.T) @ dev
            corr = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
            assert_allclose(corr, limit, rtol=1e-6)

    @pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
    def test_test_corr_weights(self):
        assert_almost_equal(
            self.mvres1.test_corr(0.5, return_weights=1)[2],
            self.res2.test_corr_weights,
            4,
        )

    @pytest.mark.parametrize(
        "endog",
        [
            np.array([]),
            np.zeros((2, 2, 2)),
        ],
    )
    def test_descstat_invalid_input(self, endog):
        with pytest.raises(ValueError):
            DescStat(endog)

    @pytest.mark.parametrize(
        ("endog", "cls", "nobs"),
        [
            (2.5, DescStatUV, 1),
            ([1.0, 2.0, 4.0], DescStatUV, 3),
            ([[1.0], [2.0], [4.0]], DescStatUV, 3),
            (pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [0.0, 1.0, 1.0]}),
             DescStatMV, 3),
        ],
        ids=["scalar", "list", "column", "dataframe"],
    )
    def test_descstat_dispatch(self, endog, cls, nobs):
        res = DescStat(endog)
        assert type(res) is cls
        assert res.nobs == nobs
        assert_allclose(res.endog, np.squeeze(np.asarray(endog, dtype=float)))


@pytest.mark.parametrize(
    ("attr", "args"),
    [
        ("test_mean", (14,)),
        ("test_var", (3,)),
        ("test_skew", (0,)),
        ("test_kurt", (0,)),
        ("test_joint_skew_kurt", (0, 0)),
    ],
)
@pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
def test_univariate_namedtuple(attr, args):
    data = np.asarray(star98.load().exog)[:50, 5]
    meth = getattr(DescStat(data), attr)

    # return_weights=True already yields three values, so the NamedTuple is
    # adopted silently
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        full = meth(*args, return_weights=True)
    assert isinstance(full, EmpLikeTestResult)
    assert len(full) == 3

    # the two-value path still warns and still returns a plain tuple
    with pytest.warns(FutureWarning, match=attr):
        legacy = meth(*args)
    assert not isinstance(legacy, EmpLikeTestResult)
    assert len(legacy) == 2
    assert_almost_equal(legacy, full[:2], 10)

    # opting in or out is silent either way
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        opted_in = meth(*args, result_object=True)
        opted_out = meth(*args, result_object=False)
    assert isinstance(opted_in, EmpLikeTestResult)
    assert opted_in.weights is not None
    assert len(opted_out) == 2


@pytest.mark.parametrize(
    ("attr", "args"),
    [
        ("mv_test_mean", (np.array([14, 56]),)),
        ("test_corr", (0.5,)),
    ],
)
@pytest.mark.thread_unsafe("calculation sets attributes and is not thread safe")
def test_multivariate_namedtuple(attr, args):
    data = np.asarray(star98.load().exog)[:50, 5:7]
    meth = getattr(DescStat(data), attr)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        full = meth(*args, return_weights=True)
    assert isinstance(full, EmpLikeTestResult)
    assert len(full) == 3

    with pytest.warns(FutureWarning, match=attr):
        legacy = meth(*args)
    assert len(legacy) == 2
    assert_almost_equal(legacy, full[:2], 10)


# For each test: its arguments, the scipy optimizer over the nuisance
# parameters, the option that stops it early, the position of its convergence
# flag in the full output, the stored result, the degrees of freedom and the
# name of the optimization in the warning
STOPPED_OPTIMIZERS = {
    "test_var": ((3,), "fminbound", {"maxfun": 1}, 2, "test_var_3", 1, "bounded"),
    "test_skew": ((0,), "fmin_powell", {"maxiter": 1}, -1, "test_skew", 1, "Powell"),
    "test_kurt": ((0,), "fmin_powell", {"maxiter": 1}, -1, "test_kurt_0", 1, "Powell"),
    "test_joint_skew_kurt": (
        (0, 0),
        "fmin_powell",
        {"maxiter": 1},
        -1,
        "test_joint_skew_kurt",
        2,
        "Powell",
    ),
    "test_corr": ((0.5,), "fmin", {"maxiter": 1}, -1, "test_corr", 1, "Nelder-Mead"),
}


@pytest.mark.parametrize("attr", list(STOPPED_OPTIMIZERS))
@pytest.mark.thread_unsafe(reason="Patches scipy.optimize")
def test_warns_without_convergence(monkeypatch, attr):
    # The iteration limits of the optimizations over the nuisance parameters
    # cannot be set, so the optimizer is patched to stop early
    args, optimizer, stop, flag_pos, ref, df, name = STOPPED_OPTIMIZERS[attr]
    data = np.asarray(star98.load().exog)[:50]
    endog = data[:, 5:7] if attr == "test_corr" else data[:, 5]
    meth = getattr(DescStat(endog), attr)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        converged = meth(*args, result_object=True)
    # Matlab, see DescStatRes in results/el_results.py; the stored values have
    # five or six significant digits
    assert_allclose(converged[:2], getattr(DescStatRes(), ref), rtol=1e-4)

    real_optimizer = getattr(optimize, optimizer)
    outputs = []

    def stop_early(*opt_args, **opt_kwargs):
        out = real_optimizer(*opt_args, **{**opt_kwargs, **stop})
        outputs.append(out)
        return out

    monkeypatch.setattr(optimize, optimizer, stop_early)
    with pytest.warns(ConvergenceWarning, match=f"The {name} optimization") as rec:
        stopped = meth(*args, result_object=True)
    # only this warning, attributed to the caller
    assert [w.category for w in rec] == [ConvergenceWarning]
    assert rec[0].filename == __file__
    # the optimizer reported that it stopped before it converged; all but
    # test_var search from several starts, and test_corr restarts the best
    assert len(outputs) == 1 or attr != "test_var"
    assert all(out[flag_pos] != 0 for out in outputs)
    # the statistic is the smallest value where the optimizer stopped, above
    # the minimum
    llr = min(out[1] for out in outputs)
    assert_allclose(stopped.llr, llr, rtol=1e-15)
    assert_allclose(stopped.pvalue, stats.chi2.sf(llr, df), rtol=1e-15)
    assert stopped.llr > converged.llr


# For each test of the skewness or the kurtosis: its arguments, the degrees of
# freedom and the positions of the tested moments in weighted_moments
SKEW_KURT_TESTS = {
    "test_skew": ((0.0,), 1, [2]),
    "test_kurt": ((1.0,), 1, [3]),
    "test_joint_skew_kurt": ((0.0, 0.0), 2, [2, 3]),
}


@pytest.mark.parametrize("nobs, seed", [(20, 19), (40, 12345), (100, 0)])
@pytest.mark.parametrize("attr", list(SKEW_KURT_TESTS))
def test_skew_kurt_location_scale(attr, nobs, seed):
    # The skewness and the kurtosis do not depend on the location and the
    # scale of the data, and neither does the statistic. The search over the
    # nuisance variance stepped to a negative variance for data with a
    # variance of about 1 or less, so that the statistic was nan, and for
    # nobs=20 the test of the kurtosis stopped at 8.15 instead of 3.82 for
    # some scales.
    args, df, moments = SKEW_KURT_TESTS[attr]
    x = np.random.default_rng(seed).standard_normal(nobs)
    results = []
    for scale, shift in [(1, 0), (0.1, 0), (10, 0), (100, -50)]:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = getattr(DescStat(scale * x + shift), attr)(*args, return_weights=True)
        results.append(res)
    res = results[0]
    assert np.isfinite(res.llr)
    for other in results[1:]:
        # the searches are the same up to rounding, which can change where
        # they stop within their tolerance
        assert_allclose(other.llr, res.llr, rtol=1e-6)
    assert_allclose(res.pvalue, stats.chi2.sf(res.llr, df), rtol=1e-12)
    # the weights sum to 1 and have the hypothesized moments, where the
    # kurtosis is the excess kurtosis; atol since a hypothesized skewness is 0
    assert_allclose(res.weights.sum(), 1, rtol=1e-8)
    assert_allclose(
        np.array(weighted_moments(x, res.weights))[moments], args, atol=1e-8
    )


@pytest.mark.parametrize(
    "attr, args, expected",
    [
        ("test_skew", (0.0,), 0.8108562501435426),
        ("test_kurt", (0.0,), 3.2817531391356773),
        ("test_joint_skew_kurt", (0.0, 0.0), 5.051230884846228),
    ],
)
def test_skew_kurt_unchanged(attr, args, expected):
    # The statistics before the change for 10 times the data, where the
    # search was finite. Both searches stop within their tolerance of the
    # minimum.
    x = np.random.default_rng(12345).standard_normal(40)
    for data in (x, 10 * x):
        res = getattr(DescStat(data), attr)(*args, result_object=True)
        assert_allclose(res.llr, expected, rtol=1e-6)


@pytest.mark.parametrize("attr, moment", [("ci_skew", 2), ("ci_kurt", 3)])
def test_ci_skew_kurt_unit_variance(attr, moment):
    # ci_skew raised a ValueError for data with a variance of about 1, since
    # the statistic was nan
    x = np.random.default_rng(12345).standard_normal(40)
    desc = DescStat(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ci = getattr(desc, attr)()
    assert_allclose(ci, getattr(DescStat(10 * x), attr)(), rtol=1e-8)
    test = "test_skew" if attr == "ci_skew" else "test_kurt"
    for limit in ci:
        res = getattr(desc, test)(limit, return_weights=True)
        assert_allclose(res.llr, stats.chi2.ppf(0.95, 1), rtol=1e-6)
        # the limit is the moment of the reweighted data
        assert_allclose(weighted_moments(x, res.weights)[moment], limit, rtol=1e-6)


@pytest.mark.parametrize(
    "dist, nobs, seed, ratio, main",
    [
        ("standard_exponential", 30, 1, 0.35, 158.19),
        ("standard_exponential", 30, 1, 0.4377, 144.41),
        ("standard_normal", 10, 1, 0.2, 38.19),
        ("standard_normal", 10, 1, 0.35, 27.33),
    ],
)
def test_var_local_minima(dist, nobs, seed, ratio, main):
    # The search over the mean stopped at a local minimum, without a warning
    x = getattr(np.random.default_rng(seed), dist)(nobs)
    var = ratio * x.var()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(x).test_var(var, return_weights=True)
    assert_allclose(res.weights.sum(), 1, rtol=1e-10)
    assert_allclose(weighted_moments(x, res.weights)[1], var, rtol=1e-8)
    assert res.llr < main / 4

    # the smallest statistic on a grid of means for which weights exist
    def llr(mean):
        z = np.column_stack((x - mean, (x - mean) ** 2 - var))
        return el_llr(z)[0] if hull_margin(z) > 1e-6 else np.inf

    grid = np.linspace(x.min(), x.max(), 2001)[1:-1]
    values = [llr(mean) for mean in grid]
    # the grid is 2e-3 of the range or closer to the minimum
    assert_allclose(res.llr, min(values), rtol=1e-3)
    assert res.llr <= min(values) * (1 + 1e-8)


@pytest.mark.parametrize("var, share", [(0.25, 0.5), (0.24, 0.6), (0.09, 0.9)])
def test_var_binary_data(var, share):
    # The variance p * (1 - p) leaves two values of the share p of ones
    x = np.r_[np.zeros(6), np.ones(10)]
    res = DescStat(x).test_var(var, return_weights=True)
    expected = -2 * (6 * np.log(16 * (1 - share) / 6) + 10 * np.log(16 * share / 10))
    assert_allclose(res.llr, expected, rtol=1e-6)
    assert_allclose(res.weights @ x, share, rtol=1e-6)


def test_feasible_means():
    x = np.array([3.0, 0.0, 1.0, 1.0, 7.0])
    # one interval for a large variance, where (7 - m) * m is at least 12
    assert_allclose(_feasible_means(x, 12.0), [[3.0, 4.0]])
    # the gap from 3 to 7 is excluded where (7 - m) * (m - 3) is above 3
    outer = np.sqrt(3.5**2 - 3)
    assert_allclose(
        _feasible_means(x, 3.0), [[3.5 - outer, 4.0], [6.0, 3.5 + outer]]
    )
    # the mean of a variance that is not possible, or only at the bound
    for var in (-1.0, 0.0, 3.5**2, 20.0):
        assert_allclose(_feasible_means(x, var), [[3.5, 3.5]])


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    "attr, test, moment, nobs, seed",
    [
        ("ci_var", "test_var", 1, 20, 1),
        ("ci_var", "test_var", 1, 30, 1),
        ("ci_skew", "test_skew", 2, 30, 0),
        ("ci_kurt", "test_kurt", 3, 30, 3),
    ],
)
def test_ci_default_bounds_skewed(attr, test, moment, nobs, seed, sign):
    # The default bounds, for normal data, did not bracket the limits, so that
    # a ValueError was raised
    x = sign * np.random.default_rng(seed).standard_exponential(nobs)
    desc = DescStat(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ci = getattr(desc, attr)()
    assert ci[0] < weighted_moments(x, np.full(nobs, 1 / nobs))[moment] < ci[1]
    for limit in ci:
        res = getattr(desc, test)(limit, return_weights=True)
        assert_allclose(res.llr, stats.chi2.ppf(0.95, 1), rtol=1e-5)
        assert_allclose(weighted_moments(x, res.weights)[moment], limit, rtol=1e-6)


def test_bracket_limit():
    calls = []

    def stat(value):
        calls.append(value)
        return abs(value - 1.0) - 5.0

    # a bound that brackets the limit is kept
    assert _bracket_limit(stat, 1.0, 7.0) == 7.0
    assert calls == [7.0]
    # the distance from the estimate is doubled, on either side
    assert _bracket_limit(stat, 1.0, 3.0) == 9.0
    assert _bracket_limit(stat, 1.0, -1.0) == -7.0
    # it stops if there is no limit
    assert _bracket_limit(lambda value: -1.0, 0.0, 1.0) == 1024.0


def test_skew_negative_weights():
    # Weights were negative where the Newton iteration did not converge, and
    # the search stopped there with a statistic of nan
    x = np.random.default_rng(0).standard_exponential(300)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(x).test_skew(1.51, return_weights=True)
    assert np.isfinite(res.llr)
    assert res.weights.min() > 0
    assert_allclose(weighted_moments(x, res.weights)[2], 1.51, rtol=1e-6)


@pytest.mark.thread_unsafe(reason="Uses matplotlib and monkeypatches Axes.contour")
@pytest.mark.matplotlib
def test_uv_plot_contour(close_figures, monkeypatch):
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    rng = np.random.default_rng(348203)
    data = rng.standard_normal(150) * 2 + 5
    uv = DescStat(data)
    mean0 = data.mean()
    var0 = data.var()

    captured = {}
    real_contour = Axes.contour

    def fake_contour(self, *args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return real_contour(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "contour", fake_contour)

    fig = uv.plot_contour(mean0 - 3, mean0 + 3, var0 * 0.5, var0 * 1.5, 0.5, 0.5)
    assert isinstance(fig, Figure)

    mu_vect, var_vect, z = captured["args"]
    levels = captured["kwargs"]["levels"]
    # levels are significance levels and must be passed to matplotlib in
    # increasing order -- matplotlib raises ValueError otherwise, which the
    # (.2, .1, .05, .01, .001) default used to trigger.
    assert list(levels) == sorted(levels)

    z = np.asarray(z)
    # z holds p-values (see _opt_var(..., pval=True)), so must lie in [0, 1]
    assert np.all((z >= 0) & (z <= 1))

    # independent recomputation via _opt_var, which is separately exercised
    # (against MATLAB-verified reference values) by test_test_var/test_ci_var
    z_expected = np.empty_like(z)
    for i, sig0 in enumerate(var_vect):
        uv.sig2_0 = sig0
        for j, mu0 in enumerate(mu_vect):
            z_expected[i, j] = uv._opt_var(mu0, pval=True)
    assert_allclose(z, z_expected)

    # the grid point closest to the sample (mean, var) should be the least
    # rejected (highest p-value) point on the grid, and clearly "inside"
    # even the tightest conventional confidence region
    i_star = int(np.argmin(np.abs(np.array(var_vect) - var0)))
    j_star = int(np.argmin(np.abs(np.array(mu_vect) - mean0)))
    assert (i_star, j_star) == np.unravel_index(np.argmax(z), z.shape)
    assert z[i_star, j_star] > 0.5


@pytest.mark.matplotlib
def test_mv_mean_contour_names_and_data(close_figures):
    rng = np.random.default_rng(5512)
    data = rng.standard_normal((30, 2)) + np.array([1.0, -1.0])
    mv = DescStat(data)
    fig = mv.mv_mean_contour(
        0.5, 1.5, -1.5, -0.5, 0.5, 0.5, var1_name="x1", var2_name="x2",
        plot_dta=True,
    )
    ax = fig.axes[0]
    assert ax.get_xlabel() == "x1"
    assert ax.get_ylabel() == "x2"
    # the data are drawn as points over the contours
    assert_allclose(ax.lines[0].get_xydata(), data, rtol=1e-12)


def test_mv_mean_contour_requires_two_variables():
    mv = DescStat(np.random.default_rng(0).standard_normal((10, 3)))
    with pytest.raises(ValueError, match="exactly two variables"):
        mv.mv_mean_contour(-1, 1, -1, 1, 0.5, 0.5)


@pytest.mark.thread_unsafe(reason="Uses matplotlib and monkeypatches Axes.contour")
@pytest.mark.matplotlib
def test_mv_mean_contour(close_figures, monkeypatch):
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    rng = np.random.default_rng(9082)
    cov = np.array([[1.0, 0.3], [0.3, 1.0]])
    data = rng.standard_normal((250, 2)) @ cov + np.array([2.0, -1.0])
    mv = DescStat(data)
    mean_mv = data.mean(0)

    captured = {}
    real_contour = Axes.contour

    def fake_contour(self, *args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return real_contour(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "contour", fake_contour)

    fig = mv.mv_mean_contour(
        mean_mv[0] - 1, mean_mv[0] + 1, mean_mv[1] - 1, mean_mv[1] + 1, 0.25, 0.25
    )
    assert isinstance(fig, Figure)

    x, y, z = captured["args"]
    z = np.asarray(z)
    # z must hold p-values (bounded in [0, 1]), not the unbounded -2 log
    # likelihood ratio statistic -- which can run into the thousands and
    # would make every requested level (<= 0.2) meaningless/degenerate,
    # since it would then only ever be crossed in an infinitesimal region
    # right at the sample mean.
    assert np.all((z >= 0) & (z <= 1))

    # independent recomputation via mv_test_mean, which is separately
    # exercised (against MATLAB-verified reference values) by
    # test_mv_test_mean
    pairs = list(itertools.product(x, y))
    z_expected = np.array(
        [mv.mv_test_mean(np.asarray(i), result_object=True).pvalue for i in pairs]
    )
    X, Y = np.meshgrid(x, y)
    z_expected = z_expected.reshape(X.shape[1], Y.shape[0]).T
    assert_allclose(z, z_expected)

    # the sample mean lies deep inside the confidence region (p ~ 1); a
    # point far away in every direction is clearly excluded (p ~ 0)
    p0 = mv.mv_test_mean(mean_mv, result_object=True).pvalue
    assert p0 > 0.99
    p_far = mv.mv_test_mean(mean_mv + 10, result_object=True).pvalue
    assert p_far < 1e-6


@pytest.mark.parametrize("where", ["below", "min", "max", "above"])
def test_test_mean_outside_range(where):
    # The empirical likelihood ratio is 0 unless mu0 is strictly between the
    # smallest and the largest observation, since no positive weights have
    # the mean mu0 (Owen, 2001, ch. 2), so -2 log of it is inf
    x = np.random.default_rng(12345).standard_normal(40)
    mu0 = {
        "below": x.min() - 1,
        "min": x.min(),
        "max": x.max(),
        "above": x.max() + 1,
    }[where]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(x).test_mean(mu0, return_weights=True)
    assert res.llr == np.inf
    assert res.pvalue == 0
    assert res.weights.shape == (40,)
    assert np.all(np.isnan(res.weights))


@pytest.mark.parametrize("end", ["min", "max"])
def test_test_mean_inside_range(end):
    # just inside the range the statistic is finite
    x = np.random.default_rng(12345).standard_normal(40)
    span = x.max() - x.min()
    mu0 = x.min() + 1e-3 * span if end == "min" else x.max() - 1e-3 * span
    res = DescStat(x).test_mean(mu0, return_weights=True)
    assert_allclose(res.llr, el_mean_llr(x, mu0), rtol=1e-10)
    assert_allclose(res.weights.sum(), 1, rtol=1e-10)


def _hull_data():
    rng = np.random.default_rng(12345)
    return rng.standard_normal((40, 2)) + np.array([1.0, 2.0])


@pytest.mark.parametrize("where", ["near", "far", "vertex", "edge"])
def test_mv_test_mean_outside_hull(where):
    # The empirical likelihood ratio is 0 unless the mean is strictly inside
    # the convex hull of the observations, so -2 log of it is inf
    x = _hull_data()
    hull = ConvexHull(x)
    if where == "near":
        mu = np.array([2.9, 0.4])
        # inside the range of each variable, but not in the hull
        assert np.all((x.min(0) < mu) & (mu < x.max(0)))
    elif where == "far":
        mu = np.array([30.0, 2.0])
    elif where == "vertex":
        mu = x[hull.vertices[0]]
    else:
        # the midpoint of an edge of the hull
        mu = x[hull.simplices[0]].mean(0)
    if where in ("near", "far"):
        assert Delaunay(x).find_simplex(mu) < 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(x).mv_test_mean(mu, return_weights=True)
    assert res.llr == np.inf
    assert res.pvalue == 0
    assert res.weights.shape == (40,)
    assert np.all(np.isnan(res.weights))


def test_mv_test_mean_inside_hull_near_edge():
    # So close to an edge of the hull that full Newton steps overshoot, but
    # inside the hull: halved steps converge. Whether they converge that close
    # depends on rounding for some edges (for the edge of observations 4 and
    # 32 in about a fifth of fits of the data changed in the last digit); for
    # the edge of observations 0 and 14 they do.
    x = _hull_data()
    edge = x[[0, 14]].mean(0)
    mv = DescStat(x)

    def mean_on_ray(t):
        return x.mean(0) + t * (edge - x.mean(0))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        farther = mv.mv_test_mean(mean_on_ray(1 - 1e-4), return_weights=True)
        res = mv.mv_test_mean(mean_on_ray(1 - 1e-6), return_weights=True)
    # the weights sum to 1 and have the hypothesized mean, up to 10 times the
    # tolerance of the iteration, which stops when they sum to 1 within 1e-8
    assert_allclose(res.weights.sum(), 1, rtol=1e-7)
    assert_allclose(res.weights @ x, mean_on_ray(1 - 1e-6), rtol=1e-7)
    assert_allclose(res.llr, -2 * np.log(len(x) * res.weights).sum(), rtol=1e-10)
    # the statistic increases along a ray from the sample mean, since the
    # confidence regions are convex and nested
    assert res.llr > farther.llr
    assert_allclose(res.pvalue, stats.chi2.sf(res.llr, 2), rtol=1e-12)


MOMENT_DATA = 10 * np.random.default_rng(12345).standard_normal(40) + 5
# the square of half the range, the largest variance of any weighting
HALF_RANGE_SQ = ((MOMENT_DATA.max() - MOMENT_DATA.min()) / 2) ** 2


@pytest.mark.parametrize(
    "attr, args",
    [
        ("test_var", (-0.1 * HALF_RANGE_SQ,)),
        ("test_var", (0.0,)),
        ("test_var", (1.01 * HALF_RANGE_SQ,)),
        ("test_var", (2 * HALF_RANGE_SQ,)),
        ("test_kurt", (-2.01,)),
        ("test_kurt", (-2.5,)),
        ("test_joint_skew_kurt", (1.0, -1.1)),
        ("test_joint_skew_kurt", (0.0, -2.5)),
    ],
)
def test_uv_impossible_moments(attr, args):
    # No positive weights give a variance that is not positive or larger than
    # the square of half the range (Popoviciu's inequality), or an excess
    # kurtosis below the squared skewness minus 2 (Pearson's inequality), so
    # that the empirical likelihood ratio is 0 for every mean and variance.
    # The statistic was 1000 to 1600, set by the iteration limit.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = getattr(DescStat(MOMENT_DATA), attr)(*args, return_weights=True)
    assert res.llr == np.inf
    assert res.pvalue == 0
    assert res.weights.shape == MOMENT_DATA.shape
    assert np.all(np.isnan(res.weights))


@pytest.mark.parametrize(
    "attr, args, moments, expected",
    [
        ("test_var", (0.9 * HALF_RANGE_SQ,), [1], 136.91696062434374),
        ("test_kurt", (-1.8,), [3], 47.054401140087116),
        ("test_joint_skew_kurt", (1.0, -0.7), [2, 3], 51.898308),
    ],
)
def test_uv_possible_moments_near_bound(attr, args, moments, expected):
    # Inside the bounds the statistic is unchanged: the values before the
    # change, which the searches over the nuisance parameters find within
    # their tolerance.  The last is from moments_brute_force, since the search
    # stopped at a local minimum of 52.71.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = getattr(DescStat(MOMENT_DATA), attr)(*args, return_weights=True)
    assert_allclose(res.llr, expected, rtol=1e-5)
    # the weights sum to 1 and have the hypothesized moments
    assert_allclose(res.weights.sum(), 1, rtol=1e-10)
    assert_allclose(
        np.array(weighted_moments(MOMENT_DATA, res.weights))[moments],
        args,
        rtol=1e-8,
    )
    assert_allclose(res.llr, -2 * np.log(40 * res.weights).sum(), rtol=1e-10)


@pytest.mark.parametrize("frac", [0.95, 0.99, 0.999])
def test_var_near_bound(frac):
    # Just inside the bound full Newton steps for the Lagrange multiplier
    # overshoot. The statistic was 1100 to 1140, with weights that summed to
    # 1e-6.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(MOMENT_DATA).test_var(frac * HALF_RANGE_SQ, return_weights=True)
    assert_allclose(res.weights.sum(), 1, rtol=1e-8)
    assert_allclose(
        weighted_moments(MOMENT_DATA, res.weights)[1], frac * HALF_RANGE_SQ, rtol=1e-8
    )
    assert_allclose(res.llr, -2 * np.log(40 * res.weights).sum(), rtol=1e-10)


def test_var_constant_data():
    # every weighting of constant data has the variance 0
    desc = DescStat(np.full(10, 3.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        possible = desc.test_var(0.0, return_weights=True)
        impossible = desc.test_var(1.0, return_weights=True)
    assert possible.llr == 0
    assert_allclose(possible.weights, np.full(10, 0.1), rtol=1e-12)
    assert impossible.llr == np.inf
    assert impossible.pvalue == 0
    assert np.all(np.isnan(impossible.weights))


CORR_DATA = (
    10
    * np.random.default_rng(12345).standard_normal((40, 2))
    @ np.array([[1.0, 0.6], [0.0, 0.8]])
    + 5
)


@pytest.mark.parametrize("corr0", [1.01, 1.5, -1.2])
def test_corr_impossible(corr0):
    # No weights give a correlation outside [-1, 1], so that the empirical
    # likelihood ratio is 0 for every mean and variance
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(CORR_DATA).test_corr(corr0, return_weights=True)
    assert res.llr == np.inf
    assert res.pvalue == 0
    assert res.weights.shape == (40,)
    assert np.all(np.isnan(res.weights))


def test_corr_possible_near_bound():
    # the value before the change
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(CORR_DATA).test_corr(0.99, return_weights=True)
    assert_allclose(res.llr, 131.34954144835098, rtol=1e-8)
    assert_allclose(res.weights.sum(), 1, rtol=1e-10)
    weighted_corr = np.cov(CORR_DATA.T, aweights=res.weights, bias=True)
    weighted_corr /= np.sqrt(np.outer(np.diag(weighted_corr), np.diag(weighted_corr)))
    assert_allclose(weighted_corr[0, 1], 0.99, rtol=1e-8)


def corr_of_weights(xy, w):
    """Correlation of the two columns of xy under the weights w"""
    dev = xy - w @ xy
    cov = (w * dev.T) @ dev
    return cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])


SCALE_DATA = np.random.default_rng(0).standard_normal(30)
SCALE_XY = np.random.default_rng(1).standard_normal((30, 2)) @ np.array(
    [[1.0, 0.6], [0.0, 0.8]]
)

# For each test: its arguments for data multiplied by a scale, and the
# positions of the tested moments in weighted_moments
UV_SCALE_TESTS = {
    "test_var": (lambda scale: (0.7 * scale**2,), [1]),
    "test_skew": (lambda scale: (0.5,), [2]),
    "test_kurt": (lambda scale: (1.0,), [3]),
    "test_joint_skew_kurt": (lambda scale: (0.3, 0.5), [2, 3]),
}


@pytest.mark.parametrize("scale", [1e-3, 1e-6, 1e3])
@pytest.mark.parametrize("attr", list(UV_SCALE_TESTS))
def test_uv_scale(attr, scale):
    # The variance of scaled data is scaled by the square, and the skewness
    # and the kurtosis do not change, so that the statistic and the weights
    # do not depend on the units of the data. The tolerance of the Newton
    # iteration for the Lagrange multiplier and of the search over the mean
    # in test_var were absolute: at a scale of 1e-3, test_kurt(1) was 0.12
    # instead of 1.22.
    args, moments = UV_SCALE_TESTS[attr]
    x = SCALE_DATA
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref = getattr(DescStat(x), attr)(*args(1.0), return_weights=True)
        res = getattr(DescStat(scale * x), attr)(*args(scale), return_weights=True)
    assert_allclose(res.llr, ref.llr, rtol=1e-8)
    assert_allclose(res.weights, ref.weights, rtol=1e-8)
    # the weights sum to 1 and give the scaled data the hypothesized moments
    assert_allclose(res.weights.sum(), 1, rtol=1e-10)
    assert_allclose(
        np.array(weighted_moments(scale * x, res.weights))[moments],
        args(scale),
        rtol=1e-8,
    )


@pytest.mark.parametrize("units", [(1e-3, 1e-3), (1e-6, 1.0), (1e3, 1e-6)])
def test_mv_scale(units):
    # The correlation does not depend on the units of either variable, and
    # the mean of scaled data is scaled. With one variable in units of 1e-6,
    # test_corr(0.3) was 1.2e-7 instead of 6.72.
    xy = SCALE_XY
    mu = np.array([0.2, 0.1])
    scale = np.array(units)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref_corr = DescStat(xy).test_corr(0.3, return_weights=True)
        ref_mean = DescStat(xy).mv_test_mean(mu, return_weights=True)
        corr = DescStat(scale * xy).test_corr(0.3, return_weights=True)
        mean = DescStat(scale * xy).mv_test_mean(scale * mu, return_weights=True)
    for res, ref in ((corr, ref_corr), (mean, ref_mean)):
        assert_allclose(res.llr, ref.llr, rtol=1e-8)
        assert_allclose(res.weights, ref.weights, rtol=1e-8)
        assert_allclose(res.weights.sum(), 1, rtol=1e-10)
    assert_allclose(corr_of_weights(scale * xy, corr.weights), 0.3, rtol=1e-8)
    assert_allclose(mean.weights @ (scale * xy), scale * mu, rtol=1e-8)


@pytest.fixture(scope="module")
def unscaled_intervals():
    # each interval is computed once, when a test first asks for it, so that
    # skipping the slow ci_corr cases skips its unscaled interval as well
    @functools.cache
    def interval(attr):
        data = SCALE_XY if attr == "ci_corr" else SCALE_DATA
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return getattr(DescStat(data), attr)()

    return interval


@pytest.mark.parametrize("scale", [1e-6, 1e3])
@pytest.mark.parametrize(
    "attr, test, power",
    [
        ("ci_var", "test_var", 2),
        ("ci_skew", "test_skew", 0),
        ("ci_kurt", "test_kurt", 0),
        pytest.param("ci_corr", "test_corr", 0, marks=pytest.mark.slow),
    ],
)
def test_ci_scale(unscaled_intervals, attr, test, power, scale):
    # The limits for the variance are scaled by the square of the scale, and
    # the others do not change. At a scale of 1e-6 every interval raised a
    # ValueError, since the statistics at the default bounds had one sign.
    if attr == "ci_corr":
        # the scales of the two variables differ
        desc = DescStat(SCALE_XY * np.array([scale, 1 / scale]))
    else:
        desc = DescStat(scale * SCALE_DATA)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ci = getattr(desc, attr)()
    expected = unscaled_intervals(attr)
    assert_allclose(np.array(ci) / scale**power, expected, rtol=1e-8)
    # the statistic at a limit is the critical value
    for limit in ci:
        res = getattr(desc, test)(limit, result_object=True)
        assert_allclose(res.llr, stats.chi2.ppf(0.95, 1), rtol=1e-6)


@pytest.mark.parametrize("scale", [1e-9, 1e-6, 1e-3, 1e3, 1e9])
@pytest.mark.parametrize("method", ["gamma", "nested-brent"])
def test_ci_mean_scale(method, scale):
    # The limits are scaled with the data. The tolerances of the root finders
    # and the default epsilon and bounds of the multiplier for "gamma" were
    # absolute: at a scale of 1e-6 the "gamma" limits were 3.4e-7 off, at
    # 1e-9 and 1e9 they raised a ValueError, and at 1e-9 the "nested-brent"
    # limits were 2e-3 off.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ci = DescStat(scale * SCALE_DATA).ci_mean(method=method)
    assert_allclose(np.array(ci) / scale, el_mean_ci(SCALE_DATA, 0.05), rtol=1e-10)


@pytest.mark.parametrize("scale", [1e-6, 1e3, 1e6])
def test_test_mean_scale(scale):
    # The tolerance of the root finder for the multiplier was absolute, so
    # that at a scale of 1e3 the weights were 2e-9 off
    ref = DescStat(SCALE_DATA).test_mean(0.3, return_weights=True)
    res = DescStat(scale * SCALE_DATA).test_mean(0.3 * scale, return_weights=True)
    assert_allclose(res.llr, el_mean_llr(SCALE_DATA, 0.3), rtol=1e-12)
    assert_allclose(res.weights, ref.weights, rtol=1e-12)
    assert_allclose(res.weights @ (scale * SCALE_DATA), 0.3 * scale, rtol=1e-12)


@pytest.mark.parametrize(
    "nobs, seed, corr0", [(8, 0, 0.5), (8, 2, 0.0), (15, 2, -0.5), (40, 1, -0.5)]
)
def test_corr_no_runtime_warning(nobs, seed, corr0):
    # Nelder-Mead tried negative variances, whose square roots are nan with a
    # RuntimeWarning, in a fifth to a third of small samples. Such values are
    # rejected.
    z = np.random.default_rng(seed).standard_normal((nobs, 2))
    xy = np.column_stack([z[:, 0], 0.5 * z[:, 0] + z[:, 1]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(xy).test_corr(corr0, return_weights=True)
    assert np.isfinite(res.llr)
    # the weights sum to 1 and have the hypothesized correlation
    assert_allclose(res.weights.sum(), 1, rtol=1e-10)
    # atol since a hypothesized correlation is 0
    assert_allclose(corr_of_weights(xy, res.weights), corr0, atol=1e-8)


@pytest.mark.parametrize("corr0", [-0.5, -0.9])
def test_corr_against_sample(corr0):
    # The sample correlation is 0.6. No weights give corr0 with the sample
    # means and variances, and the search found none, with a statistic of
    # about 1000 and a RuntimeWarning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(CORR_DATA).test_corr(corr0, return_weights=True)
    assert_allclose(res.weights.sum(), 1, rtol=1e-10)
    assert_allclose(corr_of_weights(CORR_DATA, res.weights), corr0, rtol=1e-8)
    assert_allclose(res.llr, -2 * np.log(40 * res.weights).sum(), rtol=1e-10)


LINE_X = np.arange(10.0)
# increasing, so that no pair of observations is discordant, but not on a line
MONOTONE_XY = np.column_stack([LINE_X, LINE_X + 0.1 * LINE_X**2])


@pytest.mark.parametrize(
    "xy, corr0",
    [
        # on a line: every weighting has the correlation 1 or -1
        (np.column_stack([LINE_X, 2 * LINE_X + 1]), -1.0),
        (np.column_stack([LINE_X, 2 * LINE_X + 1]), 0.0),
        (np.column_stack([LINE_X, 2 * LINE_X + 1]), 0.5),
        (np.column_stack([LINE_X, 3 - LINE_X]), 0.9),
        (np.column_stack([LINE_X, 3 - LINE_X]), 1.0),
        # every weighting has a positive covariance
        (MONOTONE_XY, 0.0),
        (MONOTONE_XY, -0.5),
        # every weighting has a negative covariance
        (MONOTONE_XY * [1, -1], 0.0),
        (MONOTONE_XY * [1, -1], 0.5),
    ],
)
def test_corr_impossible_for_data(xy, corr0):
    # The statistic was 280 to 320, set by the iteration limit
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(xy).test_corr(corr0, return_weights=True)
    assert res.llr == np.inf
    assert res.pvalue == 0
    assert np.all(np.isnan(res.weights))


@pytest.mark.parametrize("slope, corr0", [(2.0, 1.0), (-1.0, -1.0)])
def test_corr_on_line(slope, corr0):
    # every weighting of points on a line has the correlation of its slope
    xy = np.column_stack([LINE_X, slope * LINE_X + 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(xy).test_corr(corr0, return_weights=True)
    assert_allclose(res.llr, 0, atol=1e-10)
    # so that equal weights maximize the likelihood
    assert_allclose(res.weights, np.full(10, 0.1), rtol=1e-6)


@pytest.mark.parametrize("scale", [1.0, 1e-3])
@pytest.mark.parametrize("slope", [2.0, -2.0])
def test_corr_one_not_on_line(slope, scale):
    # The Cauchy-Schwarz inequality is an equality only for proportional
    # deviations, so that positive weights give a correlation of 1 or -1 only
    # to points on a line, and the statistic is inf.  It was large with a
    # ConvergenceWarning for a scale of 1, 1275 for the positive slope, and
    # 0.37 and 0.49 without a warning for 1e-3.
    xy = near_line(slope, scale)
    one_minus_abs_corr = near_line_corr(slope, scale)
    rng = np.random.default_rng(0)
    for _ in range(5):
        assert one_minus_abs_corr(rng.dirichlet(np.ones(len(xy)))) > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(xy).test_corr(np.sign(slope), return_weights=True)
    assert res.llr == np.inf
    assert res.pvalue == 0
    assert np.all(np.isnan(res.weights))


def test_corr_not_found_warns():
    # Weights on points close to a line have a correlation close to 1. No
    # weights with a correlation of 0.3 are found, which is not known to be
    # impossible.
    with pytest.warns(ConvergenceWarning, match="Newton iteration") as rec:
        res = DescStat(MONOTONE_XY).test_corr(0.3, return_weights=True)
    assert rec[0].filename == __file__
    assert np.isfinite(res.llr)
    assert res.weights.sum() < 0.5


TWO_VALUES = np.r_[np.zeros(6), np.ones(4)]


@pytest.mark.parametrize("args", [(0.5, 0.0), (1.0, 2.0), (0.0, -1.5)])
def test_joint_skew_kurt_two_values_impossible(args):
    # Every weighting of two values has an excess kurtosis of its squared
    # skewness less 2. The statistic was 210 to 240, set by the iteration
    # limit.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(TWO_VALUES).test_joint_skew_kurt(*args, return_weights=True)
    assert res.llr == np.inf
    assert res.pvalue == 0
    assert np.all(np.isnan(res.weights))


@pytest.mark.parametrize("skew0", [0.0, 1.0, -2.0])
def test_joint_skew_kurt_two_values(skew0):
    # The weight of the larger value is the only one with the skewness, and
    # the equal weights of each value are the most likely
    upper = (1 - skew0 / np.sqrt(skew0**2 + 4)) / 2
    weights = np.r_[np.full(6, (1 - upper) / 6), np.full(4, upper / 4)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(TWO_VALUES).test_joint_skew_kurt(
            skew0, skew0**2 - 2, return_weights=True
        )
    assert_allclose(res.weights, weights, rtol=1e-6)
    assert_allclose(res.llr, -2 * np.log(10 * weights).sum(), rtol=1e-6)
    assert_allclose(res.pvalue, stats.chi2.sf(res.llr, 2), rtol=1e-12)


@pytest.mark.parametrize(
    "attr, args, moments, expected",
    [
        ("test_kurt", (5.0,), [3], 0.5384438973449647),
        ("test_skew", (-3.0,), [2], None),
    ],
)
def test_skew_kurt_second_start(attr, args, moments, expected):
    # No weights meet the hypothesis with the sample mean and variance, and
    # the search from these found none
    x = np.random.default_rng(6).standard_normal(8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = getattr(DescStat(x), attr)(*args, return_weights=True)
    assert_allclose(res.weights.sum(), 1, rtol=1e-8)
    assert_allclose(
        np.array(weighted_moments(x, res.weights))[moments], args, rtol=1e-6
    )
    assert_allclose(res.llr, -2 * np.log(8 * res.weights).sum(), rtol=1e-10)
    if expected is not None:
        assert_allclose(res.llr, expected, rtol=1e-6)


@pytest.mark.parametrize("corr0", [0.0, 0.5, -0.9, 1.5])
@pytest.mark.parametrize("column", [0, 1])
def test_corr_constant_column(column, corr0):
    # Every weighting of a constant column has a variance of 0, so that no
    # weights have a correlation, and the statistic is inf.  It was about 0,
    # with a p-value of 1 and equal weights, for every corr0.
    xy = np.random.default_rng(3).standard_normal((20, 2))
    xy[:, column] = 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(xy).test_corr(corr0, return_weights=True)
    assert res.llr == np.inf
    assert res.pvalue == 0
    assert np.all(np.isnan(res.weights))


@pytest.mark.parametrize("column", [0, 1])
def test_ci_corr_constant_column(column):
    # No weights give a constant column a variance other than 0, so that
    # test_corr is inf for every value and the interval is empty.  The root
    # finder raised a ValueError about a function value of nan, after a
    # RuntimeWarning about the sample correlation.
    xy = np.random.default_rng(3).standard_normal((20, 2))
    xy[:, column] = 2.0
    desc = DescStat(xy)
    for corr0 in (-0.5, 0.0, 0.5):
        assert desc.test_corr(corr0, result_object=True).llr == np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="column is constant"):
            desc.ci_corr()


@pytest.mark.parametrize("slope", [2.0, -2.0])
def test_ci_corr_line(slope):
    # Every weighting of points on a line has the correlation of the sign of
    # its slope, so that test_corr is finite only there and the interval is
    # that point.  The root finder raised that f(a) and f(b) must have
    # different signs.
    x = np.random.default_rng(3).standard_normal(20)
    xy = np.column_stack([x, slope * x + 1])
    sign = np.sign(slope)
    weights = np.random.default_rng(5).dirichlet(np.ones(20), size=5)
    for w in weights:
        assert_allclose(corr_of_weights(xy, w), sign, rtol=1e-12)
    desc = DescStat(xy)
    assert abs(desc.test_corr(sign, result_object=True).llr) < 1e-10
    for corr0 in (-sign, 0.5 * sign, 0.999 * sign):
        assert desc.test_corr(corr0, result_object=True).llr == np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ci = desc.ci_corr()
    assert ci == (sign, sign)
    assert all(isinstance(limit, float) for limit in ci)


@pytest.mark.slow
@pytest.mark.parametrize("slope", [2.0, -2.0])
def test_ci_corr_nearly_collinear(slope):
    # Points near a line, with a sample correlation of 0.991 in absolute
    # value, still have an interval around it
    x = np.random.default_rng(3).standard_normal(20)
    noise = np.random.default_rng(4).standard_normal(20)
    xy = np.column_stack([x, slope * x + 1 + 0.3 * noise])
    desc = DescStat(xy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        low, high = desc.ci_corr()
    sample = np.corrcoef(xy.T)[0, 1]
    assert -1 < low < sample < high < 1
    # the statistic at a limit is the critical value
    for limit in (low, high):
        res = desc.test_corr(limit, result_object=True)
        assert_allclose(res.llr, stats.chi2.ppf(0.95, 1), rtol=1e-6)


def near_line(slope, scale=0.1):
    # 20 points near a line, with a sample correlation of 0.99897 in absolute
    # value for a scale of 0.1
    x = np.random.default_rng(3).standard_normal(20)
    noise = np.random.default_rng(4).standard_normal(20)
    return np.column_stack([x, slope * x + 1 + scale * noise])


@pytest.mark.thread_unsafe(reason="Patches DescStatMV._ci_limits_corr")
@pytest.mark.parametrize("slope", [2.0, -2.0])
def test_ci_corr_default_bounds_bracket(monkeypatch, slope):
    # A statistic quadratic in atanh(corr) around the sample correlation has
    # the limits tanh(atanh(r) - 2) and tanh(atanh(r) + 2), one of which is
    # beyond 0.999 or -0.999, where the default bounds were capped, so that
    # the root finder raised that f(a) and f(b) must have different signs.
    # The default bounds, 0.62 from atanh(r) for 20 observations, are moved
    # outward on that scale until they bracket the limits.
    xy = near_line(slope)
    center = np.arctanh(np.corrcoef(xy.T)[0, 1])

    def statistic_less_critical(self, corr):
        return self.r0 * (((np.arctanh(corr) - center) / 2) ** 2 - 1)

    monkeypatch.setattr(DescStatMV, "_ci_limits_corr", statistic_less_critical)
    ci = DescStat(xy).ci_corr()
    expected = np.tanh([center - 2, center + 2])
    assert np.max(np.abs(expected)) > 0.999
    assert_allclose(ci, expected, rtol=1e-10)
    # bounds that are passed are used as they are
    with pytest.raises(ValueError, match="different signs"):
        DescStat(xy).ci_corr(upper_bound=0.999, lower_bound=-0.999)


@pytest.mark.slow
@pytest.mark.parametrize("slope", [2.0, -2.0])
def test_ci_corr_limit_beyond_default_bound(slope):
    # With a sample correlation of 0.99897 in absolute value the statistic at
    # the default bound, 0.999 or -0.999, is below the critical value, so that
    # the bound is inside the interval.  It is moved toward 1 or -1 until it
    # brackets the limit; the root finder raised that f(a) and f(b) must have
    # different signs.
    xy = near_line(slope)
    desc = DescStat(xy)
    critical = stats.chi2.ppf(0.95, 1)
    sign = np.sign(slope)
    assert desc.test_corr(0.999 * sign, result_object=True).llr < critical
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        low, high = desc.ci_corr()
    sample = np.corrcoef(xy.T)[0, 1]
    assert -1 < low < sample < high < 1
    assert abs(high if slope > 0 else low) > 0.999
    # the statistic at a limit is the critical value
    for limit in (low, high):
        res = desc.test_corr(limit, result_object=True)
        assert_allclose(res.llr, critical, rtol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("slope", [2.0, -2.0])
def test_ci_corr_near_line(slope):
    # One less the absolute value of the sample correlation is 1.04e-7.  The
    # default bound on the side away from 1 or -1 was 2600 times as far from
    # 1 or -1 as the sample correlation, far outside the interval, where the
    # Newton iteration failed with a ConvergenceWarning.  The bounds of
    # Fisher's z transformation are about 3.4 and 0.3 times as far.
    scale = 1e-3
    xy = near_line(slope, scale)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        low, high = DescStat(xy).ci_corr()
    sample = np.corrcoef(xy.T)[0, 1]
    assert -1 < low < sample < high < 1
    # The statistic at a limit is the critical value, by brute force over the
    # weights.  The tolerance of the root finder, 2e-12 in the correlation,
    # moves the statistic by up to 1e-4 this close to 1 or -1.
    one_minus_abs_corr = near_line_corr(slope, scale)
    for limit in (low, high):
        target = 1 - abs(limit)
        brute = near_line_brute_force(one_minus_abs_corr, target, len(xy))
        assert_allclose(brute, stats.chi2.ppf(0.95, 1), rtol=1e-4)


def near_line_corr(slope, scale):
    """
    One less the absolute value of the correlation of points near a line

    Returns a function of the weights, computed from the residual variance of
    the noise on x, which keeps its precision near the line.
    """
    xy = near_line(slope, scale)
    x = xy[:, 0]
    noise = (xy[:, 1] - slope * x - 1) / scale

    def one_minus_abs_corr(w):
        x_dev = x - w @ x
        noise_dev = noise - w @ noise
        var_x = w @ x_dev**2
        var_noise = w @ noise_dev**2
        cov = w @ (x_dev * noise_dev)
        var_y = slope**2 * var_x + 2 * slope * scale * cov + scale**2 * var_noise
        q = scale**2 * (var_x * var_noise - cov**2) / (var_x * var_y)
        # 1 - sqrt(1 - q)
        return q / (1 + np.sqrt(1 - q))

    return one_minus_abs_corr


def near_line_brute_force(one_minus_abs_corr, target, nobs):
    # -2 log empirical likelihood ratio by brute force over the weights, from
    # equal weights; random starts give the same minimum.  Before 1.16 SciPy's
    # SLSQP warns when a step leaves the bounds and clips it; the constraints
    # are checked below.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "Values in x were outside bounds", RuntimeWarning
        )
        res = optimize.minimize(
            lambda w: -2 * np.sum(np.log(nobs * w)),
            np.full(nobs, 1.0 / nobs),
            method="SLSQP",
            bounds=[(1e-12, 1)] * nobs,
            constraints=[
                {"type": "eq", "fun": lambda w: w.sum() - 1},
                {"type": "eq", "fun": lambda w: one_minus_abs_corr(w) / target - 1},
            ],
            options={"ftol": 1e-15, "maxiter": 2000},
        )
    assert_allclose(res.x.sum(), 1, rtol=1e-10)
    assert_allclose(one_minus_abs_corr(res.x), target, rtol=1e-10)
    return res.fun


@pytest.mark.parametrize("factor", [0.5, 2.0, 3.0])
@pytest.mark.parametrize("slope", [2.0, -2.0])
@pytest.mark.parametrize("scale", [1e-3, 1e-4])
def test_corr_near_line(scale, slope, factor):
    # Points with one less the absolute value of the sample correlation of
    # 1.04e-7 for a scale of 1e-3 and 1.04e-9 for 1e-4.  Written with the
    # variances and the covariance, the estimating equations lost their
    # precision, so that the weights did not have the correlation corr0 and
    # the statistic was about 0 for a factor of 0.5.  With the equations
    # fixed, the search over the means and the variances, stretched along the
    # line, still stopped 2% to 5% above the minimum for a scale of 1e-4.
    xy = near_line(slope, scale)
    nobs = len(xy)
    one_minus_abs_corr = near_line_corr(slope, scale)
    sample = np.corrcoef(xy.T)[0, 1]
    equal = np.full(nobs, 1.0 / nobs)
    assert_allclose(one_minus_abs_corr(equal), 1 - abs(sample), rtol=1e-5)
    assert 0.104 < one_minus_abs_corr(equal) / scale**2 < 0.105
    corr0 = np.sign(slope) * (1 - factor * one_minus_abs_corr(equal))
    # exact, so that corr0 is the correlation tested
    target = 1 - abs(corr0)
    res = DescStat(xy).test_corr(corr0, result_object=True)
    # the reweighted data have the correlation corr0
    assert_allclose(res.weights.sum(), 1, rtol=1e-12)
    assert_allclose(one_minus_abs_corr(res.weights), target, rtol=1e-8)
    brute = near_line_brute_force(one_minus_abs_corr, target, nobs)
    assert_allclose(res.llr, brute, rtol=1e-6)


def corr_brute_force(xy, corr0, starts=40):
    """
    -2 log empirical likelihood ratio of a correlation, by brute force

    Maximizes sum(log(nobs * w)) over the weights directly, with SLSQP from
    many starts, subject to the weighted correlation.
    """
    nobs = len(xy)
    rng = np.random.default_rng(0)

    def weights(z):
        e = np.exp(z - z.max())
        return e / e.sum()

    def objective(z):
        return -2 * np.sum(np.log(nobs * weights(z)))

    constraint = {
        "type": "eq",
        "fun": lambda z: corr_of_weights(xy, weights(z)) - corr0,
    }
    best = np.inf
    for k in range(starts):
        z0 = rng.normal(scale=1.0 + k / 10, size=nobs) if k else np.zeros(nobs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = optimize.minimize(
                objective,
                z0,
                constraints=[constraint],
                method="SLSQP",
                options={"maxiter": 2000, "ftol": 1e-14},
            )
        if abs(corr_of_weights(xy, weights(res.x)) - corr0) < 1e-9:
            best = min(best, res.fun)
    return best


def moments_brute_force(x, moments, targets, starts=25):
    """
    -2 log empirical likelihood ratio of moments, by brute force

    Maximizes sum(log(nobs * w)) over the weights directly, with SLSQP from
    many starts, subject to the weighted moments, given by their positions
    in weighted_moments.
    """
    nobs = len(x)
    rng = np.random.default_rng(0)

    def weights(z):
        e = np.exp(z - z.max())
        return e / e.sum()

    def diff(z):
        return np.array(weighted_moments(x, weights(z)))[moments] - targets

    best = np.inf
    for k in range(starts):
        z0 = rng.normal(scale=0.5 + k / 12, size=nobs) if k else np.zeros(nobs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = optimize.minimize(
                lambda z: -2 * np.sum(np.log(nobs * weights(z))),
                z0,
                method="SLSQP",
                constraints=[{"type": "eq", "fun": diff}],
                options={"ftol": 1e-14, "maxiter": 1000},
            )
        if np.max(np.abs(diff(res.x))) < 1e-8:
            best = min(best, res.fun)
    return best


@pytest.mark.parametrize(
    "attr, moments, seed, nobs, args",
    [
        ("test_skew", [2], 15, 10, (-1.3,)),
        ("test_skew", [2], 2, 9, (2.1,)),
        ("test_skew", [2], 7, 9, (0.3,)),
        ("test_kurt", [3], 19, 8, (-1.5,)),
        ("test_kurt", [3], 1, 10, (-1.3,)),
        ("test_joint_skew_kurt", [2, 3], 6, 6, (-1.5, 1.0)),
        ("test_joint_skew_kurt", [2, 3], 22, 7, (2.7, 6.0)),
        ("test_joint_skew_kurt", [2, 3], 12, 6, (0.2, -1.7)),
    ],
)
def test_skew_kurt_local_minima(attr, moments, seed, nobs, args):
    # The statistic has local minima in the mean and the variance, and the
    # search stopped at one without a warning: 13.73, 22.18 and 1.98 instead
    # of 8.60, 12.63 and 1.80 for the skewness, 3.02 and 5.85 instead of 1.11
    # and 1.73 for the kurtosis, and 18.55, 29.21 and 21.31 instead of 0.08,
    # 4.11 and 3.28 for both.
    x = np.random.default_rng(seed).standard_normal(nobs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = getattr(DescStat(x), attr)(*args, return_weights=True)
    # Powell's method stops at a relative change of the statistic of 1e-4
    assert_allclose(res.llr, moments_brute_force(x, moments, args), rtol=1e-4)
    assert_allclose(res.pvalue, stats.chi2.sf(res.llr, len(args)), rtol=1e-12)
    assert_allclose(res.weights.sum(), 1, rtol=1e-8)
    assert_allclose(
        np.array(weighted_moments(x, res.weights))[moments], args, rtol=1e-6
    )
    assert_allclose(res.llr, -2 * np.log(nobs * res.weights).sum(), rtol=1e-10)


@pytest.mark.parametrize("skew0, kurt0", [(0.4, None), (None, 1.5), (0.4, 1.5)])
def test_moment_tilt_start(skew0, kurt0):
    # Positive weights with the mean and the variance have the moments, so
    # that the Newton iteration converges, and the statistic there is close
    # to the minimum
    desc = DescStat(MOMENT_DATA)
    desc.skew0, desc.kurt0 = skew0, kurt0
    start = _moment_tilt_start(MOMENT_DATA, skew0, kurt0)
    if kurt0 is None:
        at_start = desc._opt_skew(start)
        res = desc.test_skew(skew0, return_weights=True)
    elif skew0 is None:
        at_start = desc._opt_kurt(start)
        res = desc.test_kurt(kurt0, return_weights=True)
    else:
        at_start = desc._opt_skew_kurt(start)
        res = desc.test_joint_skew_kurt(skew0, kurt0, return_weights=True)
    assert_allclose(res.weights.sum(), 1, rtol=1e-8)
    assert res.llr * (1 - 1e-8) <= at_start < 1.5 * res.llr


def test_moment_tilt_start_impossible():
    # an excess kurtosis below the squared skewness less 2
    assert _moment_tilt_start(MOMENT_DATA, 1.0, -1.5) is None
    assert _moment_tilt_start(MOMENT_DATA, None, -2.5) is None


@pytest.mark.parametrize("seed", [7, 14, 38])
def test_corr_local_minima(seed):
    # The statistic has local minima in the means and the variances, and the
    # search from the sample values stopped at one: 27.53, 11.39 and 22.51
    # instead of 22.84, 9.73 and 17.59.
    z = np.random.default_rng(seed).standard_normal((8, 2))
    xy = np.column_stack([z[:, 0], 0.5 * z[:, 0] + z[:, 1]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(xy).test_corr(-0.5, return_weights=True)
    assert_allclose(res.llr, corr_brute_force(xy, -0.5), rtol=1e-6)
    assert_allclose(corr_of_weights(xy, res.weights), -0.5, rtol=1e-8)
    assert_allclose(res.weights.sum(), 1, rtol=1e-10)
    assert_allclose(res.llr, -2 * np.log(8 * res.weights).sum(), rtol=1e-10)


def three_values_brute_force(values, counts, skew0, kurt0, starts=200):
    """
    -2 log empirical likelihood ratio of a skewness and an excess kurtosis
    for data with three distinct values

    The weights of equal observations are equal at the maximum, as the log is
    strictly concave and the moments depend on the share of each value only.
    The three shares meet the two moments, so that the solutions are
    isolated points, which root finding from many starts finds; the
    statistic is the smallest of -2 * sum(counts * log(nobs * share /
    counts)) over them.
    """
    rng = np.random.default_rng(0)

    def shares(z):
        e = np.exp(np.r_[z, 0.0] - max(z.max(), 0.0))
        return e / e.sum()

    def moments(p):
        dev = values - p @ values
        var = p @ dev**2
        return [
            p @ dev**3 / var**1.5 - skew0,
            p @ dev**4 / var**2 - 3 - kurt0,
        ]

    best = np.inf
    for _ in range(starts):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = optimize.root(
                lambda z: moments(shares(z)), rng.normal(scale=3.0, size=2)
            )
        p = shares(res.x)
        if np.max(np.abs(moments(p))) < 1e-10:
            best = min(best, -2 * np.sum(counts * np.log(counts.sum() * p / counts)))
    return best


@pytest.mark.parametrize(
    "values, args, shares",
    [
        ([0.0, 1.0, 10.0], (0.0, 10.0), None),
        ([0.0, 1.0, 10.0], (0.0, -1.9), None),
        ([0.0, 1.0, 10.0], (1.0, 5.0), None),
        ([0.0, 1.0, 10.0], (0.0, 0.0), None),
        ([0.0, 1.0, 10.0], (2.5, 4.4), None),
        ([0.0, 1.0, 2.0], (0.5, 0.0), None),
        # a root of the polynomial has other moments and is dropped
        ([0.0, 1.0, 3.0], (-2.54, 5.44), None),
        # With d = x - 1 and m its mean, the third central moment is
        # m * (1 - 3 * q + 2 * m**2), q the share of 0 and 2, and the excess
        # kurtosis is 0 only for m = 0 and q = 1 / 3.  The skewness is of
        # third order in the difference of the shares of 0 and 2, so that
        # root finding cannot find them precisely.
        ([0.0, 1.0, 2.0], (0.0, 0.0), [1 / 6, 2 / 3, 1 / 6]),
    ],
)
def test_joint_skew_kurt_three_values(values, args, shares):
    # The mean, the variance, the skewness and the kurtosis are four
    # equations for the three shares of the values and the two nuisance
    # parameters, whose solutions are found exactly.  The search did not
    # meet them: for 0, 1 and 10 the excess kurtosis was 10.0001 instead of
    # 10, -1.89983 with a warning instead of -1.9, and 1.7e-4 instead of 0,
    # and for 0, 1 and 2 the statistic was 5.73844 instead of 5.73942.
    values = np.array(values)
    counts = np.array([4, 3, 3])
    x = np.repeat(values, counts)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(x).test_joint_skew_kurt(*args, return_weights=True)
    if shares is None:
        expected = three_values_brute_force(values, counts, *args)
        rtol = 1e-8
    else:
        expected = -2 * np.sum(counts * np.log(10 * np.array(shares) / counts))
        rtol = 1e-12
    assert_allclose(res.llr, expected, rtol=rtol)
    assert_allclose(res.weights.sum(), 1, rtol=1e-12)
    # atol for a skewness of 0
    assert_allclose(
        weighted_moments(x, res.weights)[2:], args, rtol=1e-10, atol=1e-12
    )
    assert_allclose(res.llr, -2 * np.log(10 * res.weights).sum(), rtol=1e-12)


@pytest.mark.parametrize("args", [(0.0, -2.5), (1.0, -1.5), (0.0, -3.0), (1.0, -3.0)])
def test_joint_skew_kurt_three_values_impossible(args):
    # An excess kurtosis below the squared skewness less 2 (Pearson's
    # inequality).  The polynomial of the direct solution is 0 for every mean
    # for an excess kurtosis of -3, so that the search is used for it.
    x = np.repeat([0.0, 1.0, 10.0], [4, 3, 3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DescStat(x).test_joint_skew_kurt(*args, return_weights=True)
    assert res.llr == np.inf
    assert res.pvalue == 0
    assert res.weights.shape == x.shape
    assert np.all(np.isnan(res.weights))


def skew_kurt_brute_force(x, skew0, kurt0, starts=15):
    """
    -2 log empirical likelihood ratio of a skewness and an excess kurtosis

    Maximizes sum(log(nobs * w)) over the weights directly, with SLSQP from
    many starts, subject to the weighted moments.
    """
    nobs = len(x)
    rng = np.random.default_rng(0)

    def weights(z):
        e = np.exp(z - z.max())
        return e / e.sum()

    def moment_diff(z):
        return np.array(weighted_moments(x, weights(z))[2:]) - [skew0, kurt0]

    best = np.inf
    for k in range(starts):
        z0 = rng.normal(scale=0.5 + k / 10, size=nobs) if k else np.zeros(nobs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = optimize.minimize(
                lambda z: -2 * np.sum(np.log(nobs * weights(z))),
                z0,
                method="SLSQP",
                constraints=[{"type": "eq", "fun": moment_diff}],
                options={"ftol": 1e-14, "maxiter": 1000},
            )
        if np.max(np.abs(moment_diff(res.x))) < 1e-8:
            best = min(best, res.fun)
    return best


@pytest.mark.parametrize(
    "seed, nobs, args",
    [
        (1, 6, (1.8, 2.3)),
        (13, 7, (1.2, 5.3)),
        (7, 9, (-0.6, 0.4)),
        (6, 10, (2.3, 6.0)),
        (23, 9, (-3.4, 10.6)),
    ],
)
def test_joint_skew_kurt_second_start(seed, nobs, args):
    # No weights meet the hypothesis with the sample mean and variance, and
    # the search from these stops at 415, 485, 612 and 693 with a warning, and
    # at 65.8 for the last.  The search from the mean and the variance of
    # constructed weights finds the minimum.
    x = np.random.default_rng(seed).standard_normal(nobs)
    desc = DescStat(x)
    desc.skew0, desc.kurt0 = args
    desc._opt_skew_kurt(np.array([x.mean(), x.var()]))
    assert not desc._converged
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = desc.test_joint_skew_kurt(*args, return_weights=True)
    assert_allclose(res.llr, skew_kurt_brute_force(x, *args), rtol=1e-6)
    assert_allclose(res.pvalue, stats.chi2.sf(res.llr, 2), rtol=1e-12)
    assert_allclose(res.weights.sum(), 1, rtol=1e-8)
    assert_allclose(weighted_moments(x, res.weights)[2:], args, rtol=1e-6)


@pytest.mark.parametrize(
    "seed, nobs, skew0, kurt0",
    [
        (47, 14, 1.3, 1.17),
        (41, 13, 0.53, -0.65),
        (36, 5, 0.29, 0.69),
        # close to the smallest kurtosis with the skewness
        (6, 4, 1.21, -0.5201),
        (2, 8, 1.0, 1e4),
        # not with the middle observation that is the closest to the mean
        (21, 4, -3.92, 13.366401),
    ],
)
def test_moment_start_joint(seed, nobs, skew0, kurt0):
    # Weights with the mean and the variance have the skewness and the
    # kurtosis: a linear program finds weights that meet the four equations.
    # The constructed weights have nearly all of their mass on three points,
    # so that the smallest weight can be 0 within the precision of the
    # program.
    x = 3 + 2 * np.random.default_rng(seed).standard_normal(nobs)
    mean, var = _moment_start(x, skew0, kurt0)
    dev = (x - mean) / np.sqrt(var)
    z = np.column_stack([dev, dev**2 - 1, dev**3 - skew0, dev**4 - 3 - kurt0])
    assert hull_margin(z) > -1e-6
    # which another variance does not have
    dev = (x - mean) / np.sqrt(1.5 * var)
    z = np.column_stack([dev, dev**2 - 1, dev**3 - skew0, dev**4 - 3 - kurt0])
    assert hull_margin(z) < -1e-4


@pytest.mark.parametrize(
    "x, skew0, kurt0",
    [
        (np.ones(5), 0.0, None),
        # needs a weight below the smallest one that is tried
        (SCALE_DATA, 1.0, 1e10),
        (SCALE_DATA, None, 1e10),
        # below the squared skewness less 2
        (SCALE_DATA, 1.0, -1.5),
    ],
)
def test_moment_start_none(x, skew0, kurt0):
    assert _moment_start(x, skew0, kurt0) is None


@pytest.mark.parametrize(
    "attr, args",
    [
        ("test_var", ((1 - 1e-10) * HALF_RANGE_SQ,)),
        ("test_skew", (1e10,)),
        ("test_kurt", (1e18,)),
        ("test_joint_skew_kurt", (1.0, 1e14)),
    ],
)
def test_uv_newton_not_converged_warns(attr, args):
    # Some weights have these moments, but they are too small to be found. For
    # smaller moments, rounding errors decide whether the search finds them.
    # The statistic is then not an empirical likelihood ratio statistic, since
    # the weights do not sum to 1.
    with pytest.warns(ConvergenceWarning, match="Newton iteration") as rec:
        res = getattr(DescStat(MOMENT_DATA), attr)(*args, return_weights=True)
    assert [w.filename for w in rec] == [__file__]
    assert np.isfinite(res.llr)
    assert res.weights.sum() < 0.9


@pytest.mark.thread_unsafe(reason="Patches DescStatMV._modif_newton")
def test_mv_test_mean_newton_not_converged_warns(monkeypatch):
    # A mean inside the convex hull, where the iteration converges, so that
    # it is patched to report that it did not
    mu = SCALE_XY.mean(0) + 0.1
    expected = DescStat(SCALE_XY).mv_test_mean(mu, return_weights=True)
    newton = DescStatMV._modif_newton

    def not_converged(self, *args, **kwargs):
        return newton(self, *args, **kwargs)[0], False

    monkeypatch.setattr(DescStatMV, "_modif_newton", not_converged)
    with pytest.warns(ConvergenceWarning, match="Newton iteration") as rec:
        res = DescStat(SCALE_XY).mv_test_mean(mu, return_weights=True)
    assert [w.filename for w in rec] == [__file__]
    assert_allclose(res.llr, expected.llr, rtol=1e-15)
    assert_allclose(res.weights, expected.weights, rtol=1e-15)


def test_scalar_endog():
    desc = DescStat(3.0)
    assert isinstance(desc, DescStatUV)
    assert desc.nobs == 1
    assert_allclose(np.ravel(desc.endog), [3.0], rtol=1e-15)


def test_ci_mean_bounds():
    # brackets that are passed give the interval of the default ones
    x = SCALE_DATA
    desc = DescStat(x)
    expected = el_mean_ci(x, 0.05)
    ci = desc.ci_mean(
        method="gamma", epsilon=1e-6, gamma_low=x.min() - 1e6, gamma_high=x.max() + 1e6
    )
    assert_allclose(ci, expected, rtol=1e-8)
    ci = desc.ci_mean(method="nested-brent", epsilon=1e-6)
    assert_allclose(ci, expected, rtol=1e-8)


@pytest.mark.parametrize("func", [_corr_start, _corr_tilt_start])
def test_corr_starts(func):
    # weights with the means and the variances have the correlation
    corr0 = -0.4
    mean0, var0, mean1, var1 = func(SCALE_XY, corr0)
    dev = (SCALE_XY - [mean0, mean1]) / np.sqrt([var0, var1])
    z = np.column_stack([dev, dev**2 - 1, dev[:, 0] * dev[:, 1] - corr0])
    assert hull_margin(z) > 0
    # no weights have a correlation of 1
    assert func(SCALE_XY, 1.0) is None


def test_corr_start_near_one():
    # needs a weight below the smallest one that is tried
    assert _corr_start(SCALE_XY, 1 - 1e-12) is None


@pytest.mark.parametrize(
    "x, y, expected",
    [
        ([1, 1, 2, 3], [0, 1, 1, 5], 1),
        ([1, 1, 2, 3], [5, 6, 5, 0], -1),
        ([1, 1, 2, 3], [0, 2, 1, 5], 0),
        # no pair differs in x, or in y
        ([1, 1, 1, 1], [0, 2, 1, 5], 0),
        ([0, 2, 1, 5], [1, 1, 1, 1], 0),
    ],
)
def test_concordance(x, y, expected):
    x, y = np.array(x, dtype=float), np.array(y, dtype=float)
    prods = np.subtract.outer(x, x) * np.subtract.outer(y, y)
    # the signs that every weighted covariance can have
    assert expected == np.any(prods > 0) * 1 - np.any(prods < 0) * 1
    assert _concordance(x, y) == expected


@pytest.mark.parametrize("power", [6, 8, 10])
def test_newton_small_weights(power):
    # A mean close to the largest observation needs weights as small as
    # 1e-power times those of the others, and a multiplier too large for a
    # Newton step below 1e-8.  The iteration found the weights but did not
    # report convergence, which gave a ConvergenceWarning.
    x = np.random.default_rng(0).standard_normal(20)
    ordered = np.sort(x)
    mu = ordered[-2] + (1 - 10.0**-power) * (ordered[-1] - ordered[-2])
    z = (x - mu)[:, None]
    eta, converged = _OptFuncts(x)._modif_newton(
        np.zeros(1), z, np.ones(20), return_converged=True
    )
    assert converged
    assert_allclose(1 / (20 + z @ eta), el_llr(z)[1], rtol=1e-8)
    # only the multiplier by default
    eta_only = _OptFuncts(x)._modif_newton(np.zeros(1), z, np.ones(20))
    assert_allclose(eta_only, eta, rtol=1e-15)


# Labelled mu_array. Its elements are paired with the columns of endog by
# position, with a LabelMatchingWarning where matching its index to the
# columns of endog changes the result, and matched with the option
# future.match_labels on.
def _mv_label_data():
    rng = np.random.default_rng(20261221)
    endog = rng.standard_normal((40, 3)) + [0.1, 0.2, 0.3]
    return endog, np.array([0.0, 0.3, 0.1])


def _mv_label_test(endog, mu_array):
    res = DescStatMV(endog).mv_test_mean(mu_array, result_object=True)
    return np.array([res.llr, res.pvalue])


@pytest.mark.parametrize("default", [False, True], ids=["labels", "default index"])
def test_mv_test_mean_labels_reordered(default):
    endog, mu = _mv_label_data()
    labels = [0, 1, 2] if default else ["a", "b", "c"]
    frame = pd.DataFrame(endog, columns=labels)
    mu_l = pd.Series(mu, index=labels).iloc[[2, 0, 1]]
    positional = _mv_label_test(endog, mu_l.to_numpy())
    pattern = "DescStatMV.mv_test_mean pairs"
    with pytest.warns(LabelMatchingWarning, match=pattern) as rec:
        actual = _mv_label_test(frame, mu_l)
    found = [w for w in rec if issubclass(w.category, LabelMatchingWarning)]
    assert [w.filename for w in found] == [__file__]
    assert_allclose(actual, positional, rtol=1e-12)
    with option_context("future.match_labels", True):
        actual = _mv_label_test(frame, mu_l)
    assert_allclose(actual, _mv_label_test(endog, mu), rtol=1e-12)
    assert not np.allclose(positional, actual)


def test_mv_test_mean_labels_different():
    endog, mu = _mv_label_data()
    frame = pd.DataFrame(endog, columns=["a", "b", "c"])
    mu_l = pd.Series(mu, index=["x", "y", "z"])
    with pytest.warns(LabelMatchingWarning, match="different labels"):
        actual = _mv_label_test(frame, mu_l)
    assert_allclose(actual, _mv_label_test(endog, mu), rtol=1e-12)
    with option_context("future.match_labels", True):
        with pytest.raises(ValueError, match="different labels"):
            _mv_label_test(frame, mu_l)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize(
    "case", ["identical", "default index", "array", "endog array", "list"]
)
def test_mv_test_mean_labels_unchanged(case, option):
    endog, mu = _mv_label_data()
    frame = pd.DataFrame(endog, columns=["a", "b", "c"])
    mu_l = pd.Series(mu, index=["a", "b", "c"])
    if case == "default index":
        mu_l = pd.Series(mu)
    elif case == "array":
        mu_l = mu
    elif case == "endog array":
        # Without columns, the elements are paired by position
        frame, mu_l, mu = endog, mu_l[["c", "a", "b"]], mu[[2, 0, 1]]
    elif case == "list":
        mu_l = list(mu)
    with option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        actual = _mv_label_test(frame, mu_l)
    assert_allclose(actual, _mv_label_test(endog, mu), rtol=1e-12)


def test_mv_test_mean_labels_replaced_endog():
    # The labels of the original data are not used when endog was replaced by
    # data with another number of columns
    endog, mu = _mv_label_data()
    desc = DescStatMV(pd.DataFrame(endog, columns=["a", "b", "c"]))
    desc.endog = endog[:, :2]
    mu_l = pd.Series(mu[:2], index=["b", "a"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        res = desc.mv_test_mean(mu_l, result_object=True)
    assert_allclose(res[:2], _mv_label_test(endog[:, :2], mu[:2]), rtol=1e-12)


@pytest.mark.parametrize("name", ["skew", "kurt", "corr"])
def test_moment_ci_r(name):
    # R emplik::el.test with the means and variances profiled out by optim,
    # see results/generate_results_emplike.R. The limits of uniroot are exact
    # to about 1e-9, and those for the correlation have four nuisance
    # parameters, which limits the minimum found by either optimizer.
    res = pd.read_csv(Path(__file__).parent / "results" / "emplike_r.csv")
    expected = res.loc[res["name"] == f"{name}_ci", "value"]
    exog = np.asarray(star98.load().exog)[:50, 5:7]
    if name == "corr":
        ci = DescStat(exog).ci_corr()
    else:
        ci = getattr(DescStat(exog[:, 0]), f"ci_{name}")()
    assert_allclose(ci, expected, rtol=1e-7 if name == "corr" else 1e-8)
