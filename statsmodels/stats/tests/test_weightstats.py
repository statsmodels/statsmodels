"""tests for weightstats, compares with replication

no failures but needs cleanup
update 2012-09-09:
   added test after fixing bug in covariance
   TODOs:
     - I do not remember what all the commented out code is doing
     - should be refactored to use generator or inherited tests
     - still gaps in test coverage
       - value/diff in ttest_ind is tested in test_tost.py
     - what about pandas data structures?

Author: Josef Perktold
License: BSD (3-clause)

"""

from statsmodels.compat.python import PYTHON_IMPL_WASM

from fractions import Fraction
import warnings

import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_almost_equal,
    assert_array_equal,
)
import pandas as pd
import pytest
from scipy import stats

from statsmodels import option_context
from statsmodels.stats.weightstats import (
    CompareMeans,
    DescrStatsW,
    ttest_ind,
    ttost_ind,
    ttost_paired,
    zconfint,
    ztest,
    ztost,
)
from statsmodels.tools._testing import is_python_float
from statsmodels.tools.sm_exceptions import LabelMatchingWarning
from statsmodels.tools.testing import Holder


# Mixin for tests against other packages.
class CheckExternalMixin:

    @classmethod
    def get_descriptives(cls, ddof=0):
        cls.descriptive = DescrStatsW(cls.data, cls.weights, ddof)

    def test_mean(self):
        mn = self.descriptive.mean
        assert_allclose(mn, self.mean, rtol=1e-4)

    def test_sum(self):
        sm = self.descriptive.sum
        assert_allclose(sm, self.sum, rtol=1e-4)

    def test_var(self):
        # Use vardef=wgt option in SAS to match
        var = self.descriptive.var
        assert_allclose(var, self.var, rtol=1e-4)

    def test_std(self):
        # Use vardef=wgt option in SAS to match
        std = self.descriptive.std
        assert_allclose(std, self.std, rtol=1e-4)

    def test_sem(self):
        # Use default vardef in SAS to match; only makes sense if
        # weights sum to n.
        if not hasattr(self, "sem"):
            return
        sem = self.descriptive.std_mean
        assert_allclose(sem, self.sem, rtol=1e-4)

    def test_quantiles(self):
        quant = np.asarray(self.quantiles, dtype=np.float64)
        for return_pandas in False, True:
            qtl = self.descriptive.quantile(
                self.quantile_probs, return_pandas=return_pandas
            )
            qtl = np.asarray(qtl, dtype=np.float64)
            assert_allclose(qtl, quant, rtol=1e-4)


class TestSim1(CheckExternalMixin):
    # 1d data

    # Taken from SAS
    mean = 0.401499
    sum = 12.9553441
    var = 1.08022
    std = 1.03933
    quantiles = np.r_[-1.81098, -0.84052, 0.32859, 0.77808, 2.93431]

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(9876789)
        cls.data = rs.normal(size=20)
        cls.weights = rs.uniform(0, 3, size=20)
        cls.quantile_probs = np.r_[0, 0.1, 0.5, 0.75, 1]
        cls.get_descriptives()


class TestSim1t(CheckExternalMixin):
    # 1d data with ties

    # Taken from SAS
    mean = 5.05103296
    sum = 156.573464
    var = 9.9711934
    std = 3.15771965
    quantiles = np.r_[0, 1, 5, 8, 9]

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(9876789)
        cls.data = rs.randint(0, 10, size=20)
        cls.data[15:20] = cls.data[0:5]
        cls.data[18:20] = cls.data[15:17]
        cls.weights = rs.uniform(0, 3, size=20)
        cls.quantile_probs = np.r_[0, 0.1, 0.5, 0.75, 1]
        cls.get_descriptives()


class TestSim1n(CheckExternalMixin):
    # 1d data with weights summing to n so we can check the standard
    # error of the mean

    # Taken from SAS
    mean = -0.3131058
    sum = -6.2621168
    var = 0.49722696
    std = 0.70514322
    sem = 0.15767482
    quantiles = np.r_[-1.61593, -1.45576, -0.24356, 0.16770, 1.18791]

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(4342)
        cls.data = rs.normal(size=20)
        cls.weights = rs.uniform(0, 3, size=20)
        cls.weights *= 20 / cls.weights.sum()
        cls.quantile_probs = np.r_[0, 0.1, 0.5, 0.75, 1]
        cls.get_descriptives(1)


class TestSim2(CheckExternalMixin):
    # 2d data

    # Taken from SAS
    mean = [-0.2170406, -0.2387543]
    sum = [-6.8383999, -7.5225444]
    var = [1.77426344, 0.61933542]
    std = [1.3320148, 0.78697867]
    quantiles = np.column_stack(
        (
            np.r_[-2.55277, -1.40479, -0.61040, 0.52740, 2.66246],
            np.r_[-1.49263, -1.15403, -0.16231, 0.16464, 1.83062],
        )
    )

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(2249)
        cls.data = rs.normal(size=(20, 2))
        cls.weights = rs.uniform(0, 3, size=20)
        cls.quantile_probs = np.r_[0, 0.1, 0.5, 0.75, 1]
        cls.get_descriptives()


class TestWeightstats:

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(9876789)
        n1, n2 = 20, 20
        m1, m2 = 1, 1.2
        x1 = m1 + rs.randn(n1)
        x2 = m2 + rs.randn(n2)
        x1_2d = m1 + rs.randn(n1, 3)
        x2_2d = m2 + rs.randn(n2, 3)
        w1 = rs.randint(1, 4, n1)
        w2 = rs.randint(1, 4, n2)
        cls.x1, cls.x2 = x1, x2
        cls.w1, cls.w2 = w1, w2
        cls.x1_2d, cls.x2_2d = x1_2d, x2_2d

    def test_weightstats_1(self):
        x1, x2 = self.x1, self.x2
        w1_ = 2.0 * np.ones(len(x1))
        w2_ = 2.0 * np.ones(len(x2))

        #        print ttest_ind(x1, x2)
        #        print ttest_ind(x1, x2, usevar='unequal')
        #        # print ttest_ind(x1, x2, usevar='unequal')
        #        print stats.ttest_ind(x1, x2)
        #        print ttest_ind(x1, x2, usevar='unequal', alternative='larger')
        #        print ttest_ind(x1, x2, usevar='unequal', alternative='smaller')
        #        print ttest_ind(x1, x2, usevar='unequal', weights=(w1_, w2_))
        #        print stats.ttest_ind(np.r_[x1, x1], np.r_[x2,x2])
        assert_almost_equal(
            ttest_ind(x1, x2, weights=(w1_, w2_))[:2],
            stats.ttest_ind(np.r_[x1, x1], np.r_[x2, x2]),
        )

    def test_weightstats_2(self):
        x1, x2 = self.x1, self.x2
        w1, w2 = self.w1, self.w2

        d1 = DescrStatsW(x1)
        d1w = DescrStatsW(x1, weights=w1)
        d2w = DescrStatsW(x2, weights=w2)
        x1r = d1w.asrepeats()
        x2r = d2w.asrepeats()
        #        print 'random weights'
        #        print ttest_ind(x1, x2, weights=(w1, w2))
        #        print stats.ttest_ind(x1r, x2r)
        assert_almost_equal(
            ttest_ind(x1, x2, weights=(w1, w2))[:2], stats.ttest_ind(x1r, x2r), 14
        )
        # not the same as new version with random weights/replication
        #        assert x1r.shape[0] == d1w.sum_weights
        #        assert x2r.shape[0] == d2w.sum_weights

        assert_almost_equal(x2r.mean(0), d2w.mean, 14)
        assert_almost_equal(x2r.var(), d2w.var, 14)
        assert_almost_equal(x2r.std(), d2w.std, 14)
        # note: the following is for 1d
        assert_almost_equal(np.cov(x2r, bias=1), d2w.cov, 14)
        # assert_almost_equal(np.corrcoef(np.x2r), d2w.corrcoef, 19)
        # TODO: exception in corrcoef (scalar case)

        # one-sample tests
        #        print d1.ttest_mean(3)
        #        print stats.ttest_1samp(x1, 3)
        #        print d1w.ttest_mean(3)
        #        print stats.ttest_1samp(x1r, 3)
        assert_almost_equal(d1.ttest_mean(3)[:2], stats.ttest_1samp(x1, 3), 11)
        assert_almost_equal(d1w.ttest_mean(3)[:2], stats.ttest_1samp(x1r, 3), 11)

    def test_weightstats_3(self):
        x1_2d, x2_2d = self.x1_2d, self.x2_2d
        w1, w2 = self.w1, self.w2

        d1w_2d = DescrStatsW(x1_2d, weights=w1)
        d2w_2d = DescrStatsW(x2_2d, weights=w2)
        x1r_2d = d1w_2d.asrepeats()
        x2r_2d = d2w_2d.asrepeats()

        assert_almost_equal(x2r_2d.mean(0), d2w_2d.mean, 14)
        assert_almost_equal(x2r_2d.var(0), d2w_2d.var, 14)
        assert_almost_equal(x2r_2d.std(0), d2w_2d.std, 14)
        assert_almost_equal(np.cov(x2r_2d.T, bias=1), d2w_2d.cov, 14)
        assert_almost_equal(np.corrcoef(x2r_2d.T), d2w_2d.corrcoef, 14)

        #        print d1w_2d.ttest_mean(3)
        #        # scipy.stats.ttest is also vectorized
        #        print stats.ttest_1samp(x1r_2d, 3)
        t, p, d = d1w_2d.ttest_mean(3)
        assert_almost_equal([t, p], stats.ttest_1samp(x1r_2d, 3), 11)
        # print [stats.ttest_1samp(xi, 3) for xi in x1r_2d.T]
        cm = CompareMeans(d1w_2d, d2w_2d)
        ressm = cm.ttest_ind()
        resss = stats.ttest_ind(x1r_2d, x2r_2d)
        assert_almost_equal(ressm[:2], resss, 14)

    #        does not work for 2d, levene does not use weights
    #        cm = CompareMeans(d1w_2d, d2w_2d)
    #        ressm = cm.test_equal_var()
    #        resss = stats.levene(x1r_2d, x2r_2d)
    #        assert_almost_equal(ressm[:2], resss, 14)

    def test_weightstats_ddof_tests(self):
        # explicit test that ttest and confint are independent of ddof
        # one sample case
        x1_2d = self.x1_2d
        w1 = self.w1

        d1w_d0 = DescrStatsW(x1_2d, weights=w1, ddof=0)
        d1w_d1 = DescrStatsW(x1_2d, weights=w1, ddof=1)
        d1w_d2 = DescrStatsW(x1_2d, weights=w1, ddof=2)

        # check confint independent of user ddof
        res0 = d1w_d0.ttest_mean()
        res1 = d1w_d1.ttest_mean()
        res2 = d1w_d2.ttest_mean()
        # concatenate into one array with np.r_
        assert_almost_equal(np.r_[res1], np.r_[res0], 14)
        assert_almost_equal(np.r_[res2], np.r_[res0], 14)

        res0 = d1w_d0.ttest_mean(0.5)
        res1 = d1w_d1.ttest_mean(0.5)
        res2 = d1w_d2.ttest_mean(0.5)
        assert_almost_equal(np.r_[res1], np.r_[res0], 14)
        assert_almost_equal(np.r_[res2], np.r_[res0], 14)

        # check confint independent of user ddof
        res0 = d1w_d0.tconfint_mean()
        res1 = d1w_d1.tconfint_mean()
        res2 = d1w_d2.tconfint_mean()
        assert_almost_equal(res1, res0, 14)
        assert_almost_equal(res2, res0, 14)

    def test_comparemeans_convenient_interface(self):
        x1_2d, x2_2d = self.x1_2d, self.x2_2d
        d1 = DescrStatsW(x1_2d)
        d2 = DescrStatsW(x2_2d)
        cm1 = CompareMeans(d1, d2)

        # smoke test for summary
        from statsmodels.iolib.table import SimpleTable

        for use_t in [True, False]:
            for usevar in ["pooled", "unequal"]:
                smry = cm1.summary(use_t=use_t, usevar=usevar)
                assert_(isinstance(smry, SimpleTable))

        # test for from_data method
        cm2 = CompareMeans.from_data(x1_2d, x2_2d)
        assert_(str(cm1.summary()) == str(cm2.summary()))

    def test_comparemeans_convenient_interface_1d(self):
        # same as above for 2d, just use 1d data instead
        x1_2d, x2_2d = self.x1, self.x2
        d1 = DescrStatsW(x1_2d)
        d2 = DescrStatsW(x2_2d)
        cm1 = CompareMeans(d1, d2)

        # smoke test for summary
        from statsmodels.iolib.table import SimpleTable

        for use_t in [True, False]:
            for usevar in ["pooled", "unequal"]:
                smry = cm1.summary(use_t=use_t, usevar=usevar)
                assert_(isinstance(smry, SimpleTable))

        # test for from_data method
        cm2 = CompareMeans.from_data(x1_2d, x2_2d)
        assert_(str(cm1.summary()) == str(cm2.summary()))


def _comparemeans_direct(x1, x2, use_t, usevar, value, alpha=0.05):
    """Independent closed-form oracle for a CompareMeans summary row."""
    n1, n2 = x1.shape[0], x2.shape[0]
    mean1 = np.mean(x1, axis=0)
    mean2 = np.mean(x2, axis=0)
    var1 = np.var(x1, axis=0, ddof=1)
    var2 = np.var(x2, axis=0, ddof=1)
    if usevar == "pooled":
        pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
        std_err = np.sqrt(pooled_var * (1 / n1 + 1 / n2))
        df = n1 + n2 - 2
    else:
        var_mean1 = var1 / n1
        var_mean2 = var2 / n2
        std_err = np.sqrt(var_mean1 + var_mean2)
        df = std_err**4 / (var_mean1**2 / (n1 - 1) + var_mean2**2 / (n2 - 1))

    effect = mean1 - mean2 - value
    statistic = effect / std_err
    dist = stats.t(df) if use_t else stats.norm
    pvalue = 2 * dist.sf(np.abs(statistic))
    crit = dist.ppf(1 - alpha / 2)
    conf_int = np.column_stack((effect - crit * std_err, effect + crit * std_err))
    expected = np.column_stack((effect, std_err, statistic, pvalue, conf_int))
    return np.atleast_2d(expected)


@pytest.mark.parametrize("use_t", [True, False])
@pytest.mark.parametrize("usevar", ["pooled", "unequal"])
@pytest.mark.parametrize("value", [0, 2])
@pytest.mark.parametrize("multivariate", [False, True])
def test_comparemeans_summary_value_direct_formula(use_t, usevar, value, multivariate):
    if multivariate:
        x1 = np.column_stack((np.arange(15.0), 2 * np.arange(15.0) + 3))
        x2 = np.column_stack((np.arange(15.0) - 1, 2 * np.arange(15.0) + 1))
    else:
        x1 = np.arange(15.0)
        x2 = x1 - 1

    cm = CompareMeans(DescrStatsW(x1), DescrStatsW(x2))
    smry = cm.summary(use_t=use_t, usevar=usevar, value=value)
    actual = np.array([[float(cell) for cell in row[1:]] for row in smry.data[1:]])
    expected = _comparemeans_direct(x1, x2, use_t, usevar, value)

    # The table prints coefficients to 4 decimals, and the standard error,
    # statistic, p-value, and CI limits to 3 decimals.
    assert_allclose(actual[:, 0], expected[:, 0], rtol=0, atol=5e-5)
    assert_allclose(actual[:, 1:], expected[:, 1:], rtol=0, atol=5e-4)


def _summary_numeric(smry):
    """Numeric cells of the summary table: coef, std err, stat, p, low, high."""
    return np.array([[float(cell) for cell in row[1:]] for row in smry.data[1:]])


@pytest.mark.parametrize("seed", [11260, 11401])
@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize(
    "value_kind", ["scalar", "ndarray", "list", "series", "zero-scalar", "zero-array"]
)
@pytest.mark.parametrize("use_t", [True, False])
@pytest.mark.parametrize("usevar", ["pooled", "unequal"])
def test_comparemeans_summary_array_value_closed_form(
    seed, k, value_kind, use_t, usevar
):
    # n1 != n2 and unequal variances so pooled and unequal differ.
    rng = np.random.default_rng(seed)
    n1, n2 = 23, 17
    x1 = rng.normal(loc=1.5, scale=1.4, size=(n1, k))
    x2 = rng.normal(loc=0.2, scale=0.7, size=(n2, k))

    if value_kind.startswith("zero"):
        nulls = np.zeros(k)
    else:
        nulls = np.linspace(-0.75, 0.5, k)
    expected_value = nulls
    if value_kind == "scalar":
        value = float(nulls[0])
        expected_value = np.full(k, value)
    elif value_kind == "ndarray":
        value = nulls
    elif value_kind == "list":
        value = nulls.tolist()
    elif value_kind == "series":
        value = pd.Series(nulls)
    elif value_kind == "zero-scalar":
        value = 0.0
    else:
        value = nulls

    cm = CompareMeans(DescrStatsW(x1), DescrStatsW(x2))
    smry = cm.summary(use_t=use_t, usevar=usevar, value=value)
    actual = _summary_numeric(smry)
    expected = _comparemeans_direct(x1, x2, use_t, usevar, expected_value)
    assert actual.shape == expected.shape
    # Displayed coef has 4 decimals, the remaining cells have 3 decimals.
    assert_allclose(actual[:, 0], expected[:, 0], rtol=0, atol=5e-5)
    assert_allclose(actual[:, 1:], expected[:, 1:], rtol=0, atol=5e-4)


def test_comparemeans_summary_pooled_and_unequal_differ():
    rng = np.random.default_rng(11260)
    x1 = rng.normal(loc=1.5, scale=1.6, size=(29, 3))
    x2 = rng.normal(loc=0.2, scale=0.6, size=(17, 3))
    value = np.array([-0.5, 0.0, 0.5])
    cm = CompareMeans(DescrStatsW(x1), DescrStatsW(x2))
    pooled = _summary_numeric(cm.summary(usevar="pooled", value=value))
    unequal = _summary_numeric(cm.summary(usevar="unequal", value=value))
    assert not np.allclose(pooled, unequal, rtol=0, atol=5e-4)


def test_comparemeans_summary_value_wrong_length():
    x = np.arange(30.0).reshape(10, 3) ** 2
    cm = CompareMeans(DescrStatsW(x), DescrStatsW(x + 1))
    with pytest.raises(ValueError, match="value must be a scalar or have one"):
        cm.summary(value=[0.0, 1.0])
    with pytest.raises(ValueError, match="value"):
        cm.summary(value=np.zeros((3, 1)))


def test_comparemeans_summary_default_output_unchanged():
    x1 = np.arange(15.0)
    x2 = x1 - 1
    smry = CompareMeans(DescrStatsW(x1), DescrStatsW(x2)).summary()
    expected = "\n".join(
        [
            "Test for equality of means".center(78),
            "=" * 78,
            "                 coef    std err          t      P>|t|      [0.025      0.975]",
            "-" * 78,
            "subset #1      1.0000      1.633      0.612      0.545      -2.345       4.345",
            "=" * 78,
        ]
    )
    assert str(smry) == expected


class CheckWeightstats1dMixin:

    def test_basic(self):
        x1r = self.x1r
        d1w = self.d1w

        assert_almost_equal(x1r.mean(0), d1w.mean, 14)
        assert_almost_equal(x1r.var(0, ddof=d1w.ddof), d1w.var, 14)
        assert_almost_equal(x1r.std(0, ddof=d1w.ddof), d1w.std, 14)
        var1 = d1w.var_ddof(ddof=1)
        assert_almost_equal(x1r.var(0, ddof=1), var1, 14)
        std1 = d1w.std_ddof(ddof=1)
        assert_almost_equal(x1r.std(0, ddof=1), std1, 14)
        # weighted sum of squares of the deviations from the weighted mean
        ss = ((x1r - x1r.mean(0)) ** 2).sum(0)
        assert_allclose(d1w.sumsquares, ss, rtol=1e-13)

        assert_almost_equal(np.cov(x1r.T, bias=1 - d1w.ddof), d1w.cov, 14)

        # assert_almost_equal(np.corrcoef(x1r.T), d1w.corrcoef, 14)

    def test_ttest(self):
        x1r = self.x1r
        d1w = self.d1w
        assert_almost_equal(d1w.ttest_mean(3)[:2], stats.ttest_1samp(x1r, 3), 11)

    #    def
    #        assert_almost_equal(ttest_ind(x1, x2, weights=(w1, w2))[:2],
    #                            stats.ttest_ind(x1r, x2r), 14)

    def test_ttest_2sample(self):
        x1, x2 = self.x1, self.x2
        x1r, x2r = self.x1r, self.x2r
        w1, w2 = self.w1, self.w2

        # Note: stats.ttest_ind handles 2d/nd arguments
        res_sp = stats.ttest_ind(x1r, x2r)
        assert_almost_equal(ttest_ind(x1, x2, weights=(w1, w2))[:2], res_sp, 14)

        # check correct ttest independent of user ddof
        cm = CompareMeans(
            DescrStatsW(x1, weights=w1, ddof=0), DescrStatsW(x2, weights=w2, ddof=1)
        )
        assert_almost_equal(cm.ttest_ind()[:2], res_sp, 14)

        cm = CompareMeans(
            DescrStatsW(x1, weights=w1, ddof=1), DescrStatsW(x2, weights=w2, ddof=2)
        )
        assert_almost_equal(cm.ttest_ind()[:2], res_sp, 14)

        cm0 = CompareMeans(
            DescrStatsW(x1, weights=w1, ddof=0), DescrStatsW(x2, weights=w2, ddof=0)
        )
        cm1 = CompareMeans(
            DescrStatsW(x1, weights=w1, ddof=0), DescrStatsW(x2, weights=w2, ddof=1)
        )
        cm2 = CompareMeans(
            DescrStatsW(x1, weights=w1, ddof=1), DescrStatsW(x2, weights=w2, ddof=2)
        )

        res0 = cm0.ttest_ind(usevar="unequal")
        res1 = cm1.ttest_ind(usevar="unequal")
        res2 = cm2.ttest_ind(usevar="unequal")
        assert_almost_equal(res1, res0, 14)
        assert_almost_equal(res2, res0, 14)

        # check confint independent of user ddof
        res0 = cm0.tconfint_diff(usevar="pooled")
        res1 = cm1.tconfint_diff(usevar="pooled")
        res2 = cm2.tconfint_diff(usevar="pooled")
        assert_almost_equal(res1, res0, 14)
        assert_almost_equal(res2, res0, 14)

        res0 = cm0.tconfint_diff(usevar="unequal")
        res1 = cm1.tconfint_diff(usevar="unequal")
        res2 = cm2.tconfint_diff(usevar="unequal")
        assert_almost_equal(res1, res0, 14)
        assert_almost_equal(res2, res0, 14)

    def test_confint_mean(self):
        # compare confint_mean with ttest
        d1w = self.d1w
        alpha = 0.05
        low, upp = d1w.tconfint_mean()
        t, p, d = d1w.ttest_mean(low)
        assert_almost_equal(p, alpha * np.ones(p.shape), 8)
        t, p, d = d1w.ttest_mean(upp)
        assert_almost_equal(p, alpha * np.ones(p.shape), 8)
        t, p, d = d1w.ttest_mean(np.vstack((low, upp)))
        assert_almost_equal(p, alpha * np.ones(p.shape), 8)


class CheckWeightstats2dMixin(CheckWeightstats1dMixin):

    def test_corr(self):
        x1r = self.x1r
        d1w = self.d1w

        assert_almost_equal(np.corrcoef(x1r.T), d1w.corrcoef, 14)


class TestWeightstats1d_ddof(CheckWeightstats1dMixin):

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(9876789)
        n1, n2 = 20, 20
        m1, m2 = 1, 1.2
        x1 = m1 + rs.randn(n1, 1)
        x2 = m2 + rs.randn(n2, 1)
        w1 = rs.randint(1, 4, n1)
        w2 = rs.randint(1, 4, n2)

        cls.x1, cls.x2 = x1, x2
        cls.w1, cls.w2 = w1, w2
        cls.d1w = DescrStatsW(x1, weights=w1, ddof=1)
        cls.d2w = DescrStatsW(x2, weights=w2, ddof=1)
        cls.x1r = cls.d1w.asrepeats()
        cls.x2r = cls.d2w.asrepeats()


class TestWeightstats2d(CheckWeightstats2dMixin):

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(9876789)
        n1, n2 = 20, 20
        m1, m2 = 1, 1.2
        x1 = m1 + rs.randn(n1, 3)
        x2 = m2 + rs.randn(n2, 3)
        w1 = rs.randint(1, 4, n1)
        w2 = rs.randint(1, 4, n2)
        cls.x1, cls.x2 = x1, x2
        cls.w1, cls.w2 = w1, w2

        cls.d1w = DescrStatsW(x1, weights=w1)
        cls.d2w = DescrStatsW(x2, weights=w2)
        cls.x1r = cls.d1w.asrepeats()
        cls.x2r = cls.d2w.asrepeats()


class TestWeightstats2d_ddof(CheckWeightstats2dMixin):

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(9876789)
        n1, n2 = 20, 20
        m1, m2 = 1, 1.2
        x1 = m1 + rs.randn(n1, 3)
        x2 = m2 + rs.randn(n2, 3)
        w1 = rs.randint(1, 4, n1)
        w2 = rs.randint(1, 4, n2)

        cls.x1, cls.x2 = x1, x2
        cls.w1, cls.w2 = w1, w2
        cls.d1w = DescrStatsW(x1, weights=w1, ddof=1)
        cls.d2w = DescrStatsW(x2, weights=w2, ddof=1)
        cls.x1r = cls.d1w.asrepeats()
        cls.x2r = cls.d2w.asrepeats()


class TestWeightstats2d_nobs(CheckWeightstats2dMixin):

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(9876789)
        n1, n2 = 20, 30
        m1, m2 = 1, 1.2
        x1 = m1 + rs.randn(n1, 3)
        x2 = m2 + rs.randn(n2, 3)
        w1 = rs.randint(1, 4, n1)
        w2 = rs.randint(1, 4, n2)

        cls.x1, cls.x2 = x1, x2
        cls.w1, cls.w2 = w1, w2
        cls.d1w = DescrStatsW(x1, weights=w1, ddof=0)
        cls.d2w = DescrStatsW(x2, weights=w2, ddof=1)
        cls.x1r = cls.d1w.asrepeats()
        cls.x2r = cls.d2w.asrepeats()


def test_ttest_ind_with_uneq_var():

    # from scipy
    # check vs. R
    a = (1, 2, 3)
    b = (1.1, 2.9, 4.2)
    pr = 0.53619490753126731
    tr = -0.68649512735572582
    t, p, df = ttest_ind(a, b, usevar="unequal")
    assert_almost_equal([t, p], [tr, pr], 13)

    a = (1, 2, 3, 4)
    pr = 0.84354139131608286
    tr = -0.2108663315950719
    t, p, df = ttest_ind(a, b, usevar="unequal")
    assert_almost_equal([t, p], [tr, pr], 13)


@pytest.mark.parametrize("usevar", ["pooled", "unequal"])
def test_ttest_ind_weights_none(usevar):
    # weights=None raised TypeError ("'NoneType' object is not subscriptable"),
    # it is the same as the default (None, None), unit weights
    a = [1.0, 2.0, 3.0, 4.0]
    b = [1.1, 2.9, 4.2]
    res = ttest_ind(a, b, usevar=usevar, weights=None)
    res_sp = stats.ttest_ind(a, b, equal_var=usevar == "pooled")
    assert_allclose(res[:2], res_sp, rtol=1e-12)
    assert_allclose(res, ttest_ind(a, b, usevar=usevar), rtol=1e-15)


@pytest.mark.parametrize("usevar", ["pooled", "unequal"])
def test_ttest_ind_extreme_scale(usevar):
    # At this scale the deviations and their squares are finite, but their
    # weighted sum overflows. The variance and the test result are still
    # representable, with t = -sqrt(3/2), df = 6 and p from a high precision
    # evaluation of the Student-t distribution.
    x = np.ldexp(np.array([-1.0, 1.0] * 2), 511)
    y = np.ldexp(np.array([0.0, 2.0] * 2), 511)
    with np.errstate(over="raise", invalid="raise"):
        d1 = DescrStatsW(x)
        d2 = DescrStatsW(y)
        t, p, df = CompareMeans(d1, d2).ttest_ind(usevar=usevar)
    assert_allclose(d1.var, np.ldexp(1.0, 1022))
    assert_allclose(d1.var_ddof(1), 4.0 / 3.0 * np.ldexp(1.0, 1022))
    assert_allclose(t, -np.sqrt(1.5))
    assert_allclose(p, 0.26656970338006898, rtol=1e-12)
    assert_allclose(df, 6.0)


@pytest.mark.parametrize("usevar", ["pooled", "unequal"])
def test_ttest_ind_combine_extreme_scale(usevar):
    # Each variance contribution is finite, but adding them overflows even
    # though the standard error and the degrees of freedom are
    # representable, so the contributions are normalized before combining.
    # t = -1/sqrt(2), df = 2 and p = 1 - 1/sqrt(5) for the t distribution
    # with 2 degrees of freedom.
    s = np.ldexp(1.5, 511)
    x = np.array([-s, s])
    y = np.array([0.0, 2 * s])
    with np.errstate(over="raise", invalid="raise"):
        d1 = DescrStatsW(x)
        d2 = DescrStatsW(y)
        t, p, df = CompareMeans(d1, d2).ttest_ind(usevar=usevar)
    assert_allclose(t, -1.0 / np.sqrt(2.0))
    assert_allclose(p, 1.0 - 1.0 / np.sqrt(5.0), rtol=1e-13)
    assert_allclose(df, 2.0)


@pytest.mark.parametrize("usevar", ["pooled", "unequal"])
def test_ttest_ind_zero_variance(usevar):
    # constant samples keep std_err = 0, the guard for the normalization
    # scale must not change zero variance behavior
    cm = CompareMeans(DescrStatsW(np.ones(5)), DescrStatsW(2 * np.ones(5)))
    with np.errstate(divide="ignore", invalid="ignore"):
        std = (
            cm.std_meandiff_pooledvar
            if usevar == "pooled"
            else cm.std_meandiff_separatevar
        )
        t, p, df = cm.ttest_ind(usevar=usevar)
    assert std == 0.0
    assert t == -np.inf


def test_var_extreme_scale_2d():
    # Columns at different scales need to be rescaled independently.
    x = np.column_stack(
        (np.ldexp(np.array([-1.0, 1.0] * 2), 511), np.array([-1.0, 1.0] * 2))
    )
    with np.errstate(over="raise", invalid="raise"):
        var = DescrStatsW(x).var
    assert_allclose(var, [np.ldexp(1.0, 1022), 1.0])


@pytest.mark.skipif(
    PYTHON_IMPL_WASM,
    reason="Will not work on WASM due to exception handling differences"
)
@pytest.mark.parametrize("data", [np.array([]), np.zeros((0, 2))])
def test_var_empty_input(data):
    # Empty input keeps the historical 0 / 0 -> nan result instead of raising.
    with pytest.warns(RuntimeWarning, match="invalid value encountered"):
        var = DescrStatsW(data).var
    assert np.all(np.isnan(var))


def test_ztest_ztost():
    # compare weightstats with separately tested proportion ztest ztost
    import statsmodels.stats.proportion as smprop

    x1 = [0, 1]
    w1 = [5, 15]

    res2 = smprop.proportions_ztest(15, 20.0, value=0.5)
    d1 = DescrStatsW(x1, w1)
    res1 = d1.ztest_mean(0.5)
    assert_allclose(res1, res2, rtol=0.03, atol=0.003)

    d2 = DescrStatsW(x1, np.array(w1) * 21.0 / 20)
    res1 = d2.ztest_mean(0.5)
    assert_almost_equal(res1, res2, decimal=12)

    res1 = d2.ztost_mean(0.4, 0.6)
    res2 = smprop.proportions_ztost(15, 20.0, 0.4, 0.6)
    assert_almost_equal(res1[0], res2[0], decimal=12)

    x2 = [0, 1]
    w2 = [10, 10]
    # d2 = DescrStatsW(x1, np.array(w1)*21./20)
    d2 = DescrStatsW(x2, w2)
    res1 = ztest(d1.asrepeats(), d2.asrepeats())
    res2 = smprop.proportions_chisquare(np.asarray([15, 10]), np.asarray([20.0, 20]))
    # TODO: check this is this difference expected?, see test_proportion
    assert_allclose(res1[1], res2[1], rtol=0.03)

    res1a = CompareMeans(d1, d2).ztest_ind()
    assert_allclose(res1a[1], res2[1], rtol=0.03)
    assert_almost_equal(res1a, res1, decimal=12)


def test_ztest_mean_alternative():
    # mean 1.1 and standard error sqrt(0.74 / 4), the variance uses ddof=0
    # and the standard error of the mean divides by nobs - 1
    d1 = DescrStatsW([0.5, 1.5, 1.0, 2.5, 0.0])
    zstat = 0.6 / np.sqrt(0.74 / 4)
    for alternative, pvalue in [
        ("two-sided", 2 * stats.norm.sf(zstat)),
        ("larger", stats.norm.sf(zstat)),
        ("smaller", stats.norm.cdf(zstat)),
    ]:
        res = d1.ztest_mean(0.5, alternative=alternative)
        assert_allclose(res, (zstat, pvalue), rtol=1e-13)
    # an unknown alternative raised UnboundLocalError
    with pytest.raises(ValueError, match="alternative not recognized"):
        d1.ztest_mean(0.5, alternative="bogus")


@pytest.mark.parametrize(
    "alias,canonical",
    [("2-sided", "two-sided"), ("2s", "two-sided"), ("l", "larger"), ("s", "smaller")],
)
@pytest.mark.parametrize("method", ["ttest_mean", "ztest_mean"])
def test_mean_test_alternative_deprecated_alias(method, alias, canonical):
    # the deprecated short forms raised in ttest_mean (ValueError) and
    # ztest_mean (UnboundLocalError) although ztest and the other functions
    # accept them with a FutureWarning
    d1 = DescrStatsW([0.5, 1.5, 1.0, 2.5, 0.0], weights=[1, 2, 1, 1, 3])
    test = getattr(d1, method)
    with pytest.warns(
        FutureWarning,
        match=(
            f"alternative='{alias}' is a deprecated alias for "
            rf"alternative='{canonical}' and will be removed after statsmodels "
            r"0\.17 is released"
        ),
    ):
        res_alias = test(0.5, alternative=alias)
    res = test(0.5, alternative=canonical)
    assert_allclose(res_alias, res, rtol=1e-15)
    # the deprecated forms are case sensitive like in ztest, and a value that
    # is not a string, also an unhashable one, raises the same ValueError
    for value in [alias.upper(), [alias]]:
        with pytest.raises(ValueError, match="alternative not recognized"):
            test(0.5, alternative=value)


# test for ztest and z confidence interval against R BSDA z.test
# Note: I needed to calculate the pooled standard deviation for R
#       std = np.std(np.concatenate((x-x.mean(),y-y.mean())), ddof=2)

# > zt = z.test(x, sigma.x=0.57676142668828667, y, sigma.y=0.57676142668828667)
# > cat_items(zt, "ztest.")
ztest_ = Holder()
ztest_.statistic = 6.55109865675183
ztest_.p_value = 5.711530850508982e-11
ztest_.conf_int = np.array([1.230415246535603, 2.280948389828034])
ztest_.estimate = np.array([7.01818181818182, 5.2625])
ztest_.null_value = 0
ztest_.alternative = "two.sided"
ztest_.method = "Two-sample z-Test"
ztest_.data_name = "x and y"
# > zt = z.test(x, sigma.x=0.57676142668828667, y,
#               sigma.y=0.57676142668828667, alternative="less")
# > cat_items(zt, "ztest_smaller.")
ztest_smaller = Holder()
ztest_smaller.statistic = 6.55109865675183
ztest_smaller.p_value = 0.999999999971442
ztest_smaller.conf_int = np.array([np.nan, 2.196499421109045])
ztest_smaller.estimate = np.array([7.01818181818182, 5.2625])
ztest_smaller.null_value = 0
ztest_smaller.alternative = "less"
ztest_smaller.method = "Two-sample z-Test"
ztest_smaller.data_name = "x and y"
# > zt = z.test(x, sigma.x=0.57676142668828667, y,
#               sigma.y=0.57676142668828667, alternative="greater")
# > cat_items(zt, "ztest_larger.")
ztest_larger = Holder()
ztest_larger.statistic = 6.55109865675183
ztest_larger.p_value = 2.855760072861813e-11
ztest_larger.conf_int = np.array([1.314864215254592, np.nan])
ztest_larger.estimate = np.array([7.01818181818182, 5.2625])
ztest_larger.null_value = 0
ztest_larger.alternative = "greater"
ztest_larger.method = "Two-sample z-Test"
ztest_larger.data_name = "x and y"


# > zt = z.test(x, sigma.x=0.57676142668828667, y,
#               sigma.y=0.57676142668828667, mu=1, alternative="two.sided")
# > cat_items(zt, "ztest_mu.")
ztest_mu = Holder()
ztest_mu.statistic = 2.81972854805176
ztest_mu.p_value = 0.00480642898427981
ztest_mu.conf_int = np.array([1.230415246535603, 2.280948389828034])
ztest_mu.estimate = np.array([7.01818181818182, 5.2625])
ztest_mu.null_value = 1
ztest_mu.alternative = "two.sided"
ztest_mu.method = "Two-sample z-Test"
ztest_mu.data_name = "x and y"

# > zt = z.test(x, sigma.x=0.57676142668828667, y,
#               sigma.y=0.57676142668828667, mu=1, alternative="greater")
# > cat_items(zt, "ztest_larger_mu.")
ztest_larger_mu = Holder()
ztest_larger_mu.statistic = 2.81972854805176
ztest_larger_mu.p_value = 0.002403214492139871
ztest_larger_mu.conf_int = np.array([1.314864215254592, np.nan])
ztest_larger_mu.estimate = np.array([7.01818181818182, 5.2625])
ztest_larger_mu.null_value = 1
ztest_larger_mu.alternative = "greater"
ztest_larger_mu.method = "Two-sample z-Test"
ztest_larger_mu.data_name = "x and y"

# > zt = z.test(x, sigma.x=0.57676142668828667, y,
#               sigma.y=0.57676142668828667, mu=2, alternative="less")
# > cat_items(zt, "ztest_smaller_mu.")
ztest_smaller_mu = Holder()
ztest_smaller_mu.statistic = -0.911641560648313
ztest_smaller_mu.p_value = 0.1809787183191324
ztest_smaller_mu.conf_int = np.array([np.nan, 2.196499421109045])
ztest_smaller_mu.estimate = np.array([7.01818181818182, 5.2625])
ztest_smaller_mu.null_value = 2
ztest_smaller_mu.alternative = "less"
ztest_smaller_mu.method = "Two-sample z-Test"
ztest_smaller_mu.data_name = "x and y"

# > zt = z.test(x, sigma.x=0.46436662631627995, mu=6.4,
#               alternative="two.sided")
# > cat_items(zt, "ztest_mu_1s.")
ztest_mu_1s = Holder()
ztest_mu_1s.statistic = 4.415212090914452
ztest_mu_1s.p_value = 1.009110038015147e-05
ztest_mu_1s.conf_int = np.array([6.74376372125119, 7.29259991511245])
ztest_mu_1s.estimate = 7.01818181818182
ztest_mu_1s.null_value = 6.4
ztest_mu_1s.alternative = "two.sided"
ztest_mu_1s.method = "One-sample z-Test"
ztest_mu_1s.data_name = "x"

# > zt = z.test(x, sigma.x=0.46436662631627995, mu=7.4, alternative="less")
# > cat_items(zt, "ztest_smaller_mu_1s.")
ztest_smaller_mu_1s = Holder()
ztest_smaller_mu_1s.statistic = -2.727042762035397
ztest_smaller_mu_1s.p_value = 0.00319523783881176
ztest_smaller_mu_1s.conf_int = np.array([np.nan, 7.248480744895716])
ztest_smaller_mu_1s.estimate = 7.01818181818182
ztest_smaller_mu_1s.null_value = 7.4
ztest_smaller_mu_1s.alternative = "less"
ztest_smaller_mu_1s.method = "One-sample z-Test"
ztest_smaller_mu_1s.data_name = "x"

# > zt = z.test(x, sigma.x=0.46436662631627995, mu=6.4, alternative="greater")
# > cat_items(zt, "ztest_greater_mu_1s.")
ztest_larger_mu_1s = Holder()
ztest_larger_mu_1s.statistic = 4.415212090914452
ztest_larger_mu_1s.p_value = 5.045550190097003e-06
ztest_larger_mu_1s.conf_int = np.array([6.78788289146792, np.nan])
ztest_larger_mu_1s.estimate = 7.01818181818182
ztest_larger_mu_1s.null_value = 6.4
ztest_larger_mu_1s.alternative = "greater"
ztest_larger_mu_1s.method = "One-sample z-Test"
ztest_larger_mu_1s.data_name = "x"

# > zt = z.test(x, sigma.x=0.46436662631627995, y, sigma.y=0.7069805008424409)
# > cat_items(zt, "ztest_unequal.")
ztest_unequal = Holder()
ztest_unequal.statistic = 6.12808151466544
ztest_unequal.p_value = 8.89450168270109e-10
ztest_unequal.conf_int = np.array([1.19415646579981, 2.31720717056382])
ztest_unequal.estimate = np.array([7.01818181818182, 5.2625])
ztest_unequal.null_value = 0
ztest_unequal.alternative = "two.sided"
ztest_unequal.usevar = "unequal"
ztest_unequal.method = "Two-sample z-Test"
ztest_unequal.data_name = "x and y"

# > zt = z.test(x, sigma.x=0.46436662631627995, y, sigma.y=0.7069805008424409, alternative="less")
# > cat_items(zt, "ztest_smaller_unequal.")
ztest_smaller_unequal = Holder()
ztest_smaller_unequal.statistic = 6.12808151466544
ztest_smaller_unequal.p_value = 0.999999999555275
ztest_smaller_unequal.conf_int = np.array([np.nan, 2.22692874913371])
ztest_smaller_unequal.estimate = np.array([7.01818181818182, 5.2625])
ztest_smaller_unequal.null_value = 0
ztest_smaller_unequal.alternative = "less"
ztest_smaller_unequal.usevar = "unequal"
ztest_smaller_unequal.method = "Two-sample z-Test"
ztest_smaller_unequal.data_name = "x and y"

# > zt = z.test(x, sigma.x=0.46436662631627995, y, sigma.y=0.7069805008424409, alternative="greater")
# > cat_items(zt, "ztest_larger_unequal.")
ztest_larger_unequal = Holder()
ztest_larger_unequal.statistic = 6.12808151466544
ztest_larger_unequal.p_value = 4.44725034576265e-10
ztest_larger_unequal.conf_int = np.array([1.28443488722992, np.nan])
ztest_larger_unequal.estimate = np.array([7.01818181818182, 5.2625])
ztest_larger_unequal.null_value = 0
ztest_larger_unequal.alternative = "greater"
ztest_larger_unequal.usevar = "unequal"
ztest_larger_unequal.method = "Two-sample z-Test"
ztest_larger_unequal.data_name = "x and y"


alternatives = {"less": "smaller", "greater": "larger", "two.sided": "two-sided"}


class TestZTest:
    # all examples use the same data
    # no weights used in tests

    @classmethod
    def setup_class(cls):
        cls.x1 = np.array([7.8, 6.6, 6.5, 7.4, 7.3, 7.0, 6.4, 7.1, 6.7, 7.6, 6.8])
        cls.x2 = np.array([4.5, 5.4, 6.1, 6.1, 5.4, 5.0, 4.1, 5.5])
        cls.d1 = DescrStatsW(cls.x1)
        cls.d2 = DescrStatsW(cls.x2)
        cls.cm = CompareMeans(cls.d1, cls.d2)

    def test(self):
        x1, x2 = self.x1, self.x2
        cm = self.cm

        # tc : test cases
        for tc in [
            ztest_,
            ztest_smaller,
            ztest_larger,
            ztest_mu,
            ztest_smaller_mu,
            ztest_larger_mu,
        ]:

            zstat, pval = ztest(
                x1, x2, value=tc.null_value, alternative=alternatives[tc.alternative]
            )
            assert_allclose(zstat, tc.statistic, rtol=1e-10)
            assert_allclose(pval, tc.p_value, rtol=1e-10, atol=1e-16)

            zstat, pval = cm.ztest_ind(
                value=tc.null_value, alternative=alternatives[tc.alternative]
            )
            assert_allclose(zstat, tc.statistic, rtol=1e-10)
            assert_allclose(pval, tc.p_value, rtol=1e-10, atol=1e-16)

            # overwrite nan in R's confint
            tc_conf_int = tc.conf_int.copy()
            if np.isnan(tc_conf_int[0]):
                tc_conf_int[0] = -np.inf
            if np.isnan(tc_conf_int[1]):
                tc_conf_int[1] = np.inf

            # Note: value is shifting our confidence interval in zconfint
            ci = zconfint(x1, x2, value=0, alternative=alternatives[tc.alternative])
            assert_allclose(ci, tc_conf_int, rtol=1e-10)

            ci = cm.zconfint_diff(alternative=alternatives[tc.alternative])
            assert_allclose(ci, tc_conf_int, rtol=1e-10)

            ci = zconfint(
                x1, x2, value=tc.null_value, alternative=alternatives[tc.alternative]
            )
            assert_allclose(ci, tc_conf_int - tc.null_value, rtol=1e-10)

        # unequal variances
        for tc in [ztest_unequal, ztest_smaller_unequal, ztest_larger_unequal]:
            zstat, pval = ztest(
                x1,
                x2,
                value=tc.null_value,
                alternative=alternatives[tc.alternative],
                usevar="unequal",
            )
            assert_allclose(zstat, tc.statistic, rtol=1e-10)
            assert_allclose(pval, tc.p_value, rtol=1e-10, atol=1e-16)

        # 1 sample test copy-paste
        d1 = self.d1
        for tc in [ztest_mu_1s, ztest_smaller_mu_1s, ztest_larger_mu_1s]:
            zstat, pval = ztest(
                x1, value=tc.null_value, alternative=alternatives[tc.alternative]
            )
            assert_allclose(zstat, tc.statistic, rtol=1e-10)
            assert_allclose(pval, tc.p_value, rtol=1e-10, atol=1e-16)

            zstat, pval = d1.ztest_mean(
                value=tc.null_value, alternative=alternatives[tc.alternative]
            )
            assert_allclose(zstat, tc.statistic, rtol=1e-10)
            assert_allclose(pval, tc.p_value, rtol=1e-10, atol=1e-16)

            # overwrite nan in R's confint
            tc_conf_int = tc.conf_int.copy()
            if np.isnan(tc_conf_int[0]):
                tc_conf_int[0] = -np.inf
            if np.isnan(tc_conf_int[1]):
                tc_conf_int[1] = np.inf

            # Note: value is shifting our confidence interval in zconfint
            ci = zconfint(x1, value=0, alternative=alternatives[tc.alternative])
            assert_allclose(ci, tc_conf_int, rtol=1e-10)

            ci = d1.zconfint_mean(alternative=alternatives[tc.alternative])
            assert_allclose(ci, tc_conf_int, rtol=1e-10)


def test_weightstats_len_1():
    x1 = [1]
    w1 = [1]
    d1 = DescrStatsW(x1, w1)
    assert (d1.quantile([0.0, 0.5, 1.0]) == 1).all()


def test_weightstats_2d_w1():
    x1 = [[1], [2]]
    w1 = [[1], [2]]
    d1 = DescrStatsW(x1, w1)
    print(len(np.array(w1).shape))
    assert (d1.quantile([0.5, 1.0]) == 2).all().all()


def test_weightstats_2d_w2():
    x1 = [[1]]
    w1 = [[1]]
    d1 = DescrStatsW(x1, w1)
    assert (d1.quantile([0, 0.5, 1.0]) == 1).all().all()


def test_invalid_usevar_raises():
    rs = np.random.RandomState(90210)
    x1 = rs.standard_normal(20)
    x2 = rs.standard_normal(20) + 0.5
    cm = CompareMeans(DescrStatsW(x1), DescrStatsW(x2))

    with pytest.raises(ValueError, match="usevar"):
        cm.ttest_ind(usevar="not-a-usevar")
    with pytest.raises(ValueError, match="usevar"):
        cm.ztest_ind(usevar="not-a-usevar")
    with pytest.raises(ValueError, match="usevar"):
        cm.tconfint_diff(usevar="not-a-usevar")
    with pytest.raises(ValueError, match="usevar"):
        cm.zconfint_diff(usevar="not-a-usevar")
    with pytest.raises(ValueError, match="usevar"):
        ttest_ind(x1, x2, usevar="not-a-usevar")
    with pytest.raises(ValueError, match="usevar"):
        ztest(x1, x2, usevar="not-a-usevar")
    # zconfint only implements "pooled", unlike the other five
    with pytest.raises(ValueError, match="usevar"):
        zconfint(x1, x2, usevar="unequal")


@pytest.mark.parametrize(
    "alias,canonical",
    [("2-sided", "two-sided"), ("2s", "two-sided"), ("l", "larger"), ("s", "smaller")],
)
def test_alternative_deprecated_alias(alias, canonical):
    # undocumented short forms accepted by the shared _*stat_generic /
    # _*confint_generic helpers still work but warn, and are equivalent to
    # spelling out the documented alternative
    x1 = [1, 2, 3, 4, 5, 6, 2, 4, 6, 8]

    # the version-scoped message wiring is a real call site, not just a
    # string_like-level unit test: "removed after statsmodels 0.17"
    with pytest.warns(
        FutureWarning, match=r"removed after statsmodels 0\.17 is released"
    ):
        stat_alias, pval_alias = ztest(x1, value=3, alternative=alias)
    stat, pval = ztest(x1, value=3, alternative=canonical)
    assert stat_alias == stat
    assert pval_alias == pval

    with pytest.warns(FutureWarning, match="is a deprecated alias"):
        low_alias, upp_alias = zconfint(x1, alternative=alias)
    low, upp = zconfint(x1, alternative=canonical)
    assert low_alias == low
    assert upp_alias == upp


def test_alternative_invalid():
    x1 = [1, 2, 3, 4, 5, 6, 2, 4, 6, 8]
    with pytest.raises(ValueError, match="alternative must be one of"):
        ztest(x1, value=3, alternative="bogus")
    with pytest.raises(ValueError, match="alternative not recognized"):
        DescrStatsW(x1).ttest_mean(3, alternative="bogus")


def test_ttost_mean_matches_two_one_sided_ttests():
    # ttost_mean (TOST) is documented as combining two one-sided ttest_mean
    # calls at the equivalence bounds; check its three-part return value
    # against calling ttest_mean directly at each bound.
    rng = np.random.default_rng(348923)
    x = rng.normal(loc=0.3, scale=1.2, size=40)
    d1 = DescrStatsW(x)

    low, upp = -0.5, 0.5
    pvalue, lower, upper = d1.ttost_mean(low, upp)

    t1, pv1, df1 = d1.ttest_mean(low, alternative="larger")
    t2, pv2, df2 = d1.ttest_mean(upp, alternative="smaller")

    assert_allclose(lower, (t1, pv1, df1))
    assert_allclose(upper, (t2, pv2, df2))
    assert_allclose(pvalue, max(pv1, pv2))


def test_ztost_ind_matches_two_one_sided_ztests():
    # ztost_ind (TOST) is documented as combining two one-sided ztest_ind
    # calls at the equivalence bounds; check its three-part return value
    # against calling ztest_ind directly at each bound, for both usevar
    # options.
    rng = np.random.default_rng(93482)
    x1 = rng.normal(loc=1.0, scale=1.0, size=30)
    x2 = rng.normal(loc=0.6, scale=1.3, size=35)
    cm = CompareMeans(DescrStatsW(x1), DescrStatsW(x2))

    low, upp = -0.2, 0.8
    for usevar in ("pooled", "unequal"):
        pvalue, tt1, tt2 = cm.ztost_ind(low, upp, usevar=usevar)

        tt1_expected = cm.ztest_ind(alternative="larger", usevar=usevar, value=low)
        tt2_expected = cm.ztest_ind(alternative="smaller", usevar=usevar, value=upp)

        assert_allclose(tt1, tt1_expected)
        assert_allclose(tt2, tt2_expected)
        assert_allclose(pvalue, max(tt1_expected[1], tt2_expected[1]))


def test_tost_rejects_inverted_interval():
    # an inverted equivalence interval (low >= upp) used to combine two
    # one-sided tests against an empty interval and silently return a
    # meaningless p-value
    rng = np.random.default_rng(348923)
    x1 = rng.normal(size=30)
    x2 = rng.normal(size=30)
    d1 = DescrStatsW(x1)
    cm = CompareMeans(DescrStatsW(x1), DescrStatsW(x2))
    match = "equivalence interval must satisfy low < upp"
    with pytest.raises(ValueError, match=match):
        d1.ttost_mean(low=1.0, upp=-1.0)
    with pytest.raises(ValueError, match=match):
        d1.ztost_mean(low=1.0, upp=-1.0)
    with pytest.raises(ValueError, match=match):
        cm.ttost_ind(low=1.0, upp=-1.0)
    with pytest.raises(ValueError, match=match):
        cm.ztost_ind(low=1.0, upp=-1.0)
    # the module-level wrappers funnel through the same methods
    with pytest.raises(ValueError, match=match):
        ttost_ind(x1, x2, low=1.0, upp=-1.0)
    with pytest.raises(ValueError, match=match):
        ttost_paired(x1, x2, low=1.0, upp=-1.0)
    with pytest.raises(ValueError, match=match):
        ztost(x1, low=1.0, upp=-1.0, x2=x2)


def test_zconfint_alpha_out_of_range():
    # alpha outside (0, 1) previously returned (inf, -inf) silently
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError, match="alpha must be in the range"):
        zconfint(x, alpha=2)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        zconfint(x, alpha=0)
    lo, hi = zconfint(x, alpha=0.05)
    assert np.isfinite([lo, hi]).all()


def test_descrstatsw_negative_weights_raises():
    # negative observation weights are invalid; previously they were silently
    # accepted and propagated nan into the summary statistics
    x = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="weights must be non-negative"):
        DescrStatsW(x, weights=np.array([1.0, -2.0, 1.0]))
    # zero weights remain allowed
    d = DescrStatsW(x, weights=np.array([1.0, 0.0, 1.0]))
    assert_allclose(d.mean, 2.0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_descrstatsw_nonfinite_weights_raises(bad):
    # NaN is not negative and inf passed the check for negative weights. The
    # mean and variance were nan, but quantile returned values.
    x = np.array([1.0, 2.0, 3.0, 5.0])
    w = np.array([1.0, bad, 1.0, 2.0])
    with pytest.raises(ValueError, match="weights must be finite"):
        DescrStatsW(x, weights=w)
    with pytest.raises(ValueError, match="weights must be finite"):
        DescrStatsW(np.column_stack([x, x**2]), weights=pd.Series(w))
    # also if the weights are passed through the functions of the module
    with pytest.raises(ValueError, match="weights must be finite"):
        ttest_ind(x, x + 1, weights=(w, np.ones(4)))
    with pytest.raises(ValueError, match="weights must be finite"):
        CompareMeans.from_data(x, x + 1, weights1=w)


def test_descrstatsw_all_zero_weights_raises():
    # The weights are a sample of no observations. The mean and variance were
    # nan, quantile returned values and the degrees of freedom of ttest_mean
    # were -1.
    x = np.array([1.0, 2.0, 3.0, 5.0])
    with pytest.raises(ValueError, match="at least one weight must be positive"):
        DescrStatsW(x, weights=np.zeros(4))
    with pytest.raises(ValueError, match="at least one weight must be positive"):
        DescrStatsW(np.column_stack([x, x**2]), weights=[0, 0, 0, 0])
    with pytest.raises(ValueError, match="at least one weight must be positive"):
        ttest_ind(x, x + 1, weights=(np.zeros(4), np.ones(4)))
    # one positive weight is valid, empty data keeps its nan results, see
    # test_var_empty_input
    d = DescrStatsW(x, weights=np.array([0.0, 0.0, 2.0, 0.0]))
    assert_allclose(d.mean, 3.0)
    assert_allclose(d.quantile([0.25, 0.75]), [3.0, 3.0])


def test_tconfint_alpha_out_of_range():
    # alpha outside (0, 1) previously returned (inf, -inf) silently
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError, match="alpha must be in the range"):
        DescrStatsW(x).tconfint_mean(alpha=2)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        DescrStatsW(x).tconfint_mean(alpha=0)
    assert np.isfinite(DescrStatsW(x).tconfint_mean()).all()


def _quantile_fraction_oracle(data, weights, probs):
    """Evaluate the documented cumulative-weight definition exactly."""
    weights = [Fraction(str(weight)) for weight in weights]
    total = sum(weights)
    values = sorted(set(data))
    cumulative = []
    running = Fraction(0)
    for value in values:
        running += sum(
            weight
            for observed, weight in zip(data, weights, strict=True)
            if observed == value
        )
        cumulative.append(running)

    expected = []
    for prob in probs:
        target = Fraction(str(prob)) * total
        for value, boundary in zip(values, cumulative, strict=True):
            if target < boundary:
                expected.append(value)
                break
            if target == boundary and value != values[-1]:
                expected.append((value + values[values.index(value) + 1]) / 2)
                break
        else:
            expected.append(values[-1])
    return expected


@pytest.mark.parametrize(
    "data,weights,probs",
    [
        ([1, 2], [1, 1], [0.5]),
        ([1, 2], [1, 3], [0, 0.25, 0.5, 0.75, 1]),
        ([-2, -1], [1, 1], [0.5]),
        ([-1, 1], [1, 1], [0.5]),
        ([-2, 1], [1, 1], [0, 0.25, 0.5, 0.75, 1]),
        (
            [np.iinfo(np.int64).max - 1, np.iinfo(np.int64).max],
            [1, 1],
            [0.5],
        ),
        (
            [np.iinfo(np.int64).min, np.iinfo(np.int64).min + 1],
            [1, 1],
            [0.5],
        ),
        (
            [np.iinfo(np.uint64).max - 1, np.iinfo(np.uint64).max],
            [1, 1],
            [0.5],
        ),
        ([-9223372036854775808, 9223372036854775807], [1, 1], [0.5]),
        ([-9007199254740993, 9007199254740992], [1, 1], [0.5]),
        (
            [3, 1, 2, 1, 3],
            [1, 2, 3, 4, 5],
            [0, 0.2, 0.4, 0.6, 0.8, 1],
        ),
        (
            [3, 1, 2, 1, 3],
            [1, 2, 3, 4, 5],
            [0.1, 0.3, 0.5, 0.7, 0.9],
        ),
    ],
)
def test_quantile_integer_midpoint_fraction_oracle(data, weights, probs):
    expected = _quantile_fraction_oracle(data, weights, probs)
    result = DescrStatsW(np.array(data), weights).quantile(
        probs, return_pandas=False
    )
    assert_allclose(result, expected, rtol=1e-15)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint64])
def test_quantile_integer_no_midpoint_preserves_dtype(dtype):
    data = np.array([1, 2, 3], dtype=dtype)
    result = DescrStatsW(data, [1, 1, 1]).quantile(
        [0, 0.25, 1], return_pandas=False
    )
    assert result.dtype == dtype
    assert_array_equal(result, [1, 1, 3])


@pytest.mark.parametrize("return_pandas", [True, False])
@pytest.mark.parametrize("as_series", [True, False])
def test_quantile_integer_midpoint_pandas(return_pandas, as_series):
    data = np.array([1, 2])
    weights = np.array([1, 1])
    probs = np.array([0.5])
    data_before = data.copy()
    weights_before = weights.copy()
    probs_before = probs.copy()
    data = pd.Series(data) if as_series else data
    result = DescrStatsW(data, weights).quantile(probs, return_pandas=return_pandas)
    expected = _quantile_fraction_oracle([1, 2], [1, 1], [0.5])
    assert_allclose(result, expected, rtol=1e-15)
    if return_pandas:
        assert isinstance(result, pd.Series)
        assert result.index.tolist() == probs.tolist()
        assert result.index.name == "p"
    else:
        assert isinstance(result, np.ndarray)
    assert_array_equal(data, data_before)
    assert_array_equal(weights, weights_before)
    assert_array_equal(probs, probs_before)


def test_quantile_integer_midpoint_2d():
    data = np.array([[1, -1, 5], [2, 1, 5]])
    weights = np.array([1, 1])
    probs = np.array([0, 0.5, 1])
    expected = np.column_stack(
        [
            _quantile_fraction_oracle(data[:, col], weights, probs)
            for col in range(data.shape[1])
        ]
    )
    result = DescrStatsW(data, weights).quantile(probs, return_pandas=False)
    assert result.dtype.kind == "f"
    assert_allclose(result, expected, rtol=1e-15)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_quantile_float_midpoint_control(dtype):
    data = np.array([1, 2], dtype=dtype)
    result = DescrStatsW(data, [1, 1]).quantile([0.5], return_pandas=False)
    assert result.dtype == dtype
    assert_allclose(result, [1.5], rtol=1e-15)


def test_quantile_probs_out_of_range():
    # probs outside [0, 1] previously silently extrapolated quantiles
    # beyond the data range
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError, match="probs must be in the range"):
        DescrStatsW(x).quantile(np.array([-0.1, 0.5]))
    with pytest.raises(ValueError, match="probs must be in the range"):
        DescrStatsW(x).quantile(np.array([0.5, 2.0]))
    q = DescrStatsW(x).quantile(np.array([0.25, 0.75]))
    assert np.isfinite(q).all()


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_ztest_zconfint_ddof_array_like(container):
    # ddof is array_like with one value per column, a list or tuple raised
    # TypeError in nobs - ddof
    rng = np.random.default_rng(4290315)
    x1 = rng.standard_normal((20, 3))
    x2 = rng.standard_normal((15, 3)) + 0.3
    ddof = container([1.0, 0.0, 2.5])

    # one sample: z = mean / sqrt(sum of squares / (nobs * (nobs - ddof)))
    ss = ((x1 - x1.mean(0)) ** 2).sum(0)
    zstat = x1.mean(0) / np.sqrt(ss / (20 * (20 - np.array([1.0, 0.0, 2.5]))))
    assert_allclose(ztest(x1, ddof=ddof)[0], zstat, rtol=1e-13)

    # each column with its own scalar ddof
    res = {
        usevar: ztest(x1, x2, value=0.1, ddof=ddof, usevar=usevar)
        for usevar in ["pooled", "unequal"]
    }
    ci = zconfint(x1, x2, ddof=ddof)
    ci1 = zconfint(x1, ddof=ddof)
    for j, ddof_j in enumerate([1.0, 0.0, 2.5]):
        for usevar in ["pooled", "unequal"]:
            res_j = ztest(x1[:, j], x2[:, j], value=0.1, ddof=ddof_j, usevar=usevar)
            assert_allclose(np.array(res[usevar])[:, j], res_j, rtol=1e-13)
        ci_j = zconfint(x1[:, j], x2[:, j], ddof=ddof_j)
        assert_allclose(np.array(ci)[:, j], ci_j, rtol=1e-13)
        ci1_j = zconfint(x1[:, j], ddof=ddof_j)
        assert_allclose(np.array(ci1)[:, j], ci1_j, rtol=1e-13)


def test_ztest_zconfint_negative_ddof_raises():
    # a negative ddof previously inflated the denominator (nobs - ddof) and
    # silently shrank the estimated variance
    x1 = np.array([1.0, 2.0, 3.0, 4.0])
    x2 = np.array([2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError, match="ddof must be non-negative"):
        ztest(x1, x2, ddof=-5)
    with pytest.raises(ValueError, match="ddof must be non-negative"):
        zconfint(x1, x2, ddof=-5)
    assert np.isfinite(ztest(x1, x2)[1])


# Hand computed with the definition in the quantile docstring. For data
# 1, 2, 3, 4 and probs 0.25, 0.5, 0.75 the unweighted cumulative weights
# are 1, 2, 3, 4, so each p * 4 falls on a cumulative weight and the quantile
# is the midpoint (1.5, 2.5, 3.5). With weights 2, 1, 1, 2 the cumulative
# weights are 2, 3, 4, 6 and the sum is 6: p * 6 = 1.5 < 2 gives 1, 3 is a
# cumulative weight and gives (2 + 3) / 2 = 2.5, 4.5 lies in (4, 6) and gives 4.
QUANTILE_PROBS = [0.25, 0.5, 0.75]
QUANTILE_WEIGHTS = [
    (None, np.array([1.5, 2.5, 3.5])),
    (np.array([2.0, 1.0, 1.0, 2.0]), np.array([1.0, 2.5, 4.0])),
]


@pytest.mark.parametrize("weights, expected", QUANTILE_WEIGHTS)
@pytest.mark.parametrize(
    "data, name",
    [
        (pd.Series([1.0, 2.0, 3.0, 4.0], name="score"), "score"),
        (pd.Series([1.0, 2.0, 3.0, 4.0]), None),
        (np.array([1.0, 2.0, 3.0, 4.0]), None),
    ],
    ids=["named", "unnamed", "ndarray"],
)
def test_quantile_pandas_series_name_preserved(data, name, weights, expected):
    result = DescrStatsW(data, weights).quantile(QUANTILE_PROBS)
    assert isinstance(result, pd.Series)
    assert result.name == name
    assert result.index.name == "p"
    assert_allclose(result.index.to_numpy(), QUANTILE_PROBS)
    assert_allclose(result.to_numpy(), expected)


@pytest.mark.parametrize("weights, expected", QUANTILE_WEIGHTS)
def test_quantile_pandas_dataframe_columns_preserved(weights, expected):
    # unsorted labels: the stored labels must not be sorted
    values = np.column_stack([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]])
    data = pd.DataFrame(values, columns=["b", "a"])
    result = DescrStatsW(data, weights).quantile(QUANTILE_PROBS)
    expected_frame = pd.DataFrame(
        np.column_stack([expected, 10 * expected]),
        columns=["b", "a"],
        index=pd.Index(QUANTILE_PROBS, name="p"),
    )
    pd.testing.assert_frame_equal(result, expected_frame)


def test_quantile_generic_labels_for_ndarray_unchanged():
    data = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    result = DescrStatsW(data).quantile([0.25, 0.75])
    assert result.columns.tolist() == ["col1", "col2"]


def test_quantile_pandas_multiindex_and_named_columns():
    # unsorted labels: the stored labels must not be sorted
    columns = pd.MultiIndex.from_tuples([("g", "b"), ("g", "a")], names=["grp", "var"])
    data = pd.DataFrame([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], columns=columns)
    result = DescrStatsW(data).quantile([0.25, 0.75])
    assert isinstance(result.columns, pd.MultiIndex)
    assert result.columns.names == ["grp", "var"]
    assert result.columns.tolist() == columns.tolist()

    named = pd.Index(["b", "a"], name="vars")
    data = pd.DataFrame([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], columns=named)
    result = DescrStatsW(data).quantile([0.25, 0.75])
    assert result.columns.name == "vars"
    assert result.columns.tolist() == ["b", "a"]


class _NoInitDescrStatsW(DescrStatsW):
    # a subclass that does not call super().__init__
    def __init__(self, data):
        self.data = np.asarray(data)
        self.weights = np.ones(self.data.shape[0])
        self.ddof = 0


@pytest.mark.parametrize("ndim", [1, 2])
def test_quantile_without_label_attributes(ndim):
    # objects not created by __init__ of this version, for example unpickled
    # from an earlier release, or subclasses that do not call super().__init__
    data = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    if ndim == 1:
        data = data[:, 0]
    result = _NoInitDescrStatsW(data).quantile([0.25, 0.75])
    # generic labels, first column of the hand computed values 1.5, 3.5
    first = result if ndim == 1 else result["col1"]
    assert result.index.name == "p"
    assert_allclose(first.to_numpy(), [1.5, 3.5])


# Labelled inputs, see docs/source/labelled_inputs.rst. Weights are paired
# with the rows of their data by position, with a LabelMatchingWarning where
# matching by label would differ, and by label with the option
# future.match_labels. The samples of ttost_paired and the inputs of the
# private generic tests are always matched by label.

LABELS = ["s3", "s1", "s5", "s2", "s6", "s4"]
OTHER = ["u", "v", "w", "x", "y", "z"]
LX1 = np.array([1.2, 0.4, 2.5, 1.9, 0.7, 1.4])
LX2 = np.array([0.3, 1.1, 0.8, -0.2, 0.9, 0.5])
LW = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
# positions and, in the case "shuffled default", labels: int64 as pandas
# creates integer labels, also where the default integer of NumPy is int32
PERM = np.array([2, 0, 5, 1, 4, 3], dtype=np.int64)


def _flat(res):
    if isinstance(res, tuple):
        return np.hstack([_flat(r) for r in res])
    return np.ravel(np.asarray(res, dtype=float))


def _frame(x1, x2):
    # 2-d data with the index of x1
    if isinstance(x1, pd.Series):
        return pd.DataFrame({"p": x1, "q": np.asarray(x2)}, index=x1.index)
    return np.column_stack([x1, x2])


def _compare_ttest(other, weights):
    return DescrStatsW(LX1).get_compare(other, weights=weights).ttest_ind()


WEIGHT_SITES = {
    "DescrStatsW": lambda x1, x2, w: (
        DescrStatsW(x1, weights=w).mean,
        DescrStatsW(x1, weights=w).var,
    ),
    "DescrStatsW 2-d": lambda x1, x2, w: DescrStatsW(_frame(x1, x2), weights=w).mean,
    "DescrStatsW.get_compare": lambda x1, x2, w: _compare_ttest(x1, w),
    "ttest_ind weights[0]": lambda x1, x2, w: ttest_ind(x1, LX2, weights=(w, None)),
    "ttest_ind weights[1]": lambda x1, x2, w: ttest_ind(LX2, x1, weights=(None, w)),
    "ttost_ind": lambda x1, x2, w: ttost_ind(x1, x1 - 0.5, -1, 1, weights=(w, w)),
    "CompareMeans.from_data": lambda x1, x2, w: CompareMeans.from_data(
        x1, x1 - 0.5, weights1=w, weights2=w
    ).ttest_ind(),
    "ttost_paired": lambda x1, x2, w: ttost_paired(x1, x2, -1, 1, weights=w),
}


def _weight_cases():
    # data index, weights, weights paired by position, weights paired by
    # label (None: raises), whether the option off warns
    w = pd.Series(LW, index=LABELS)
    default = pd.RangeIndex(6)
    return {
        "identical": (LABELS, w, LW, LW, False),
        "reordered": (LABELS, w.iloc[PERM], LW[PERM], LW, True),
        "different": (LABELS, w.set_axis(OTHER), LW, None, True),
        "default index": (LABELS, w.reset_index(drop=True), LW, LW, False),
        "shuffled default": (
            default,
            pd.Series(LW[PERM], index=PERM),
            LW[PERM],
            LW,
            True,
        ),
        "default data": (default, w, LW, LW, False),
        "ndarray": (LABELS, LW, LW, LW, False),
        "ndarray data": (None, w, LW, LW, False),
    }


WEIGHT_CASES = _weight_cases()


def _data(index):
    if index is None:
        return LX1, LX2
    return pd.Series(LX1, index=index), pd.Series(LX2, index=index)


@pytest.mark.parametrize("case", list(WEIGHT_CASES))
@pytest.mark.parametrize("site", list(WEIGHT_SITES))
def test_weights_labels_option_off(site, case):
    func = WEIGHT_SITES[site]
    index, weights, by_position, _, warns = WEIGHT_CASES[case]
    x1, x2 = _data(index)
    expected = _flat(func(LX1, LX2, by_position))
    if warns:
        with pytest.warns(LabelMatchingWarning, match="pairs labelled") as record:
            result = func(x1, x2, weights)
        assert all(r.filename == __file__ for r in record)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            result = func(x1, x2, weights)
    assert_allclose(_flat(result), expected, rtol=1e-13)


@pytest.mark.parametrize("case", list(WEIGHT_CASES))
@pytest.mark.parametrize("site", list(WEIGHT_SITES))
def test_weights_labels_option_on(site, case):
    func = WEIGHT_SITES[site]
    index, weights, _, by_label, _ = WEIGHT_CASES[case]
    x1, x2 = _data(index)
    with option_context("future.match_labels", True):
        if by_label is None:
            with pytest.raises(ValueError, match="different labels"):
                func(x1, x2, weights)
            return
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            result = func(x1, x2, weights)
    assert_allclose(_flat(result), _flat(func(LX1, LX2, by_label)), rtol=1e-13)


def _pair_cases():
    # x1, x2, then the values of x1 and x2 matched by hand and their labels,
    # the reference labels (None: raises)
    x1 = pd.Series(LX1, index=LABELS)
    x2 = pd.Series(LX2, index=LABELS)
    labels = pd.Index(LABELS)
    return {
        "identical": (x1, x2, LX1, LX2, labels),
        "reordered": (x1, x2.iloc[PERM], LX1, LX2, labels),
        "different": (x1, x2.set_axis(OTHER), None, None, None),
        "default index": (x1, x2.reset_index(drop=True), LX1, LX2, labels),
        "default first": (x1.reset_index(drop=True), x2, LX1, LX2, labels),
        # the first labels that are not a default index are the reference
        "shuffled default": (
            pd.Series(LX1),
            pd.Series(LX2[PERM], index=PERM),
            LX1[PERM],
            LX2[PERM],
            pd.Index(PERM),
        ),
        "ndarray": (x1, LX2, LX1, LX2, labels),
        "arrays": (LX1, LX2, LX1, LX2, None),
    }


PAIR_CASES = _pair_cases()


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize("transform", [None, stats.rankdata])
@pytest.mark.parametrize("case", list(PAIR_CASES))
def test_ttost_paired_labels(case, transform, match_labels):
    # the samples are matched by label whatever the option
    x1, x2, values1, values2, _ = PAIR_CASES[case]
    with option_context("future.match_labels", match_labels):
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            if values1 is None:
                with pytest.raises(ValueError, match="different labels"):
                    ttost_paired(x1, x2, -1, 1, transform=transform)
                return
            result = ttost_paired(x1, x2, -1, 1, transform=transform)
    expected = ttost_paired(values1, values2, -1, 1, transform=transform)
    assert_allclose(_flat(result), _flat(expected), rtol=1e-13)


def _generic_calls():
    from statsmodels.stats import weightstats as ws

    # each pairs a labelled value (x1) with a second labelled input (x2), and
    # an array (LW) by position
    return {
        "_tstat_generic": lambda x1, x2: ws._tstat_generic(
            x1, x2, LW, 5, "two-sided", diff=0.1
        ),
        "_zstat_generic": lambda x1, x2: ws._zstat_generic(
            x1, x2, LW, "larger", diff=0.1
        ),
        "_zstat_generic2": lambda x1, x2: ws._zstat_generic2(x1, x2 + 2, "smaller"),
        "_tconfint_generic": lambda x1, x2: ws._tconfint_generic(
            x1, x2 + 2, 5, 0.05, "two-sided"
        ),
        "_zconfint_generic": lambda x1, x2: ws._zconfint_generic(
            x1, x2 + 2, 0.05, "two-sided"
        ),
    }


GENERIC_CALLS = _generic_calls()


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize("case", list(PAIR_CASES))
@pytest.mark.parametrize("name", list(GENERIC_CALLS))
def test_generic_tests_labels(name, case, match_labels):
    # The inputs are matched by label whatever the option; the results are
    # Series with the reference labels if an input is a Series, and arrays
    # otherwise
    func = GENERIC_CALLS[name]
    x1, x2, values1, values2, labels = PAIR_CASES[case]
    with option_context("future.match_labels", match_labels):
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            if values1 is None:
                with pytest.raises(ValueError, match="different labels"):
                    func(x1, x2)
                return
            result = func(x1, x2)
    expected = func(values1, values2)
    assert_allclose(_flat(result), _flat(expected), rtol=1e-13)
    if labels is None:
        assert isinstance(result[0], np.ndarray)
    else:
        assert isinstance(result[0], pd.Series)
        pd.testing.assert_index_equal(result[0].index, labels)


def test_ttost_paired_labels_regression():
    # pandas aligned x1 - x2 with a union, which gave nan for a default index
    # next to labels and for other labels
    x1 = pd.Series(LX1, index=LABELS)
    expected = ttost_paired(LX1, LX2, -1, 1)[0]
    assert_allclose(ttost_paired(x1, pd.Series(LX2), -1, 1)[0], expected, rtol=1e-13)
    with pytest.raises(ValueError, match=r"ttost_paired: x2\.index and x1\.index"):
        ttost_paired(x1, pd.Series(LX2, index=OTHER), -1, 1)


def test_weights_labels_warning_text():
    x1 = pd.Series(LX1, index=LABELS)
    weights = pd.Series(LW, index=LABELS).iloc[PERM]
    msg = (
        r"ttest_ind pairs labelled inputs by position\..*weights\[0\]\.index "
        r"has the labels of x1\.index in another order and will be reordered"
    )
    with pytest.warns(LabelMatchingWarning, match=msg):
        ttest_ind(x1, LX2, weights=(weights, None))


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize(
    "columns, expected",
    [
        (["p", "q"], [0, 1]),
        (["q", "p"], [1, 0]),
        ([0, 1], [0, 1]),
        (["p", "r"], None),
    ],
)
def test_ttost_paired_labels_columns(columns, expected, match_labels):
    # the columns of DataFrames are matched as their index; pandas aligned
    # them in x1 - x2
    x1 = pd.DataFrame({"p": LX1, "q": LX2}, index=LABELS)
    values2 = np.column_stack([LX2[::-1], 0.5 * LX1])
    x2 = pd.DataFrame(values2, index=LABELS, columns=columns)
    with option_context("future.match_labels", match_labels):
        if expected is None:
            with pytest.raises(ValueError, match=r"x2\.columns and x1\.columns"):
                ttost_paired(x1, x2, -1, 1)
            return
        result = ttost_paired(x1, x2, -1, 1)
    desired = ttost_paired(x1.to_numpy(), values2[:, expected], -1, 1)
    assert_allclose(_flat(result), _flat(desired), rtol=1e-13)


# Hypothesized values next to the columns of a DataFrame: the calls take two
# samples and the values under the null hypothesis
COLUMN_SITES = {
    "ttest_mean": lambda x1, x2, v: DescrStatsW(x1).ttest_mean(v),
    "ztest_mean": lambda x1, x2, v: DescrStatsW(x1).ztest_mean(v, "larger"),
    "ttost_mean": lambda x1, x2, v: DescrStatsW(x1).ttost_mean(v, v + 1),
    "ztost_mean": lambda x1, x2, v: DescrStatsW(x1).ztost_mean(v, v + 1),
    "CompareMeans.ttest_ind": lambda x1, x2, v: CompareMeans.from_data(
        x1, x2, weights2=LW
    ).ttest_ind(usevar="unequal", value=v),
    "CompareMeans.ztest_ind": lambda x1, x2, v: CompareMeans.from_data(
        x1, x2
    ).ztest_ind(value=v),
    "CompareMeans.ttost_ind": lambda x1, x2, v: CompareMeans.from_data(
        x1, x2, ddof2=1
    ).ttost_ind(v, v + 1),
    "CompareMeans.ztost_ind": lambda x1, x2, v: CompareMeans.from_data(
        x1, x2
    ).ztost_ind(v, v + 1),
    "CompareMeans.summary": lambda x1, x2, v: [
        [float(cell) for cell in row[1:]]
        for row in CompareMeans.from_data(x1, x2).summary(value=v).data[1:]
    ],
    "ttest_ind": lambda x1, x2, v: ttest_ind(x1, x2, value=v),
    "ttost_ind": lambda x1, x2, v: ttost_ind(x1, x2, v, v + 1),
    "ttost_ind transform": lambda x1, x2, v: ttost_ind(
        x1, x2, v, v + 1, transform=np.exp
    ),
    "ttost_paired": lambda x1, x2, v: ttost_paired(x1, x2, v, v + 1),
    "ztest": lambda x1, x2, v: ztest(x1, x2, value=v),
    "ztost": lambda x1, x2, v: ztost(x1, v, v + 1, x2=x2),
    "zconfint": lambda x1, x2, v: zconfint(x1, x2, value=v),
}


COLUMN_DATA = np.column_stack([LX1, 2 * LX2, LX1 * LX2 + LW / 5])
COLUMN_DATA2 = np.column_stack([LX2, LX1, LW / 4 + LX1])
COLUMN_VALUES = np.array([0.1, 0.5, -0.3])


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize("site", list(COLUMN_SITES))
def test_columns_labels_reordered(site, match_labels):
    func = COLUMN_SITES[site]
    x1 = pd.DataFrame(COLUMN_DATA, columns=["p", "q", "r"])
    order = [2, 0, 1]
    x2 = pd.DataFrame(COLUMN_DATA2, columns=["p", "q", "r"])
    value = pd.Series(COLUMN_VALUES, index=["p", "q", "r"]).iloc[order]
    if match_labels:
        expected = func(COLUMN_DATA, COLUMN_DATA2, COLUMN_VALUES)
        with option_context("future.match_labels", True):
            result = func(x1, x2, value)
        assert_allclose(_flat(result), _flat(expected), rtol=1e-13)
        return
    with pytest.warns(LabelMatchingWarning, match="will be reordered") as record:
        result = func(x1, x2, value)
    assert len(record) == 1
    assert record[0].filename == __file__
    expected = func(COLUMN_DATA, COLUMN_DATA2, COLUMN_VALUES[order])
    assert_allclose(_flat(result), _flat(expected), rtol=1e-13)


@pytest.mark.parametrize("site", list(COLUMN_SITES))
def test_columns_labels_different(site):
    func = COLUMN_SITES[site]
    x1 = pd.DataFrame(COLUMN_DATA, columns=["p", "q", "r"])
    x2 = pd.DataFrame(COLUMN_DATA2, columns=["p", "q", "r"])
    value = pd.Series(COLUMN_VALUES, index=["p", "q", "z"])
    with option_context("future.match_labels", True):
        with pytest.raises(ValueError, match="different labels"):
            func(x1, x2, value)
    with pytest.warns(LabelMatchingWarning, match="which will raise a ValueError"):
        result = func(x1, x2, value)
    expected = func(COLUMN_DATA, COLUMN_DATA2, COLUMN_VALUES)
    assert_allclose(_flat(result), _flat(expected), rtol=1e-13)


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize("site", list(COLUMN_SITES))
def test_columns_labels_by_position(site, match_labels):
    # a default index, arrays and a single column are not matched
    func = COLUMN_SITES[site]
    x1 = pd.DataFrame(COLUMN_DATA, columns=["p", "q", "r"])
    x2 = pd.DataFrame(COLUMN_DATA2, columns=["p", "q", "r"])
    one = slice(0, 1)
    calls = [
        ((x1, x2, pd.Series(COLUMN_VALUES)), COLUMN_VALUES, slice(None)),
        ((x1, COLUMN_DATA2, COLUMN_VALUES), COLUMN_VALUES, slice(None)),
    ]
    if site != "ttost_paired":
        other = x2[["p"]].rename(columns={"p": "z"})
        calls.append(((x1[["p"]], other, 0.1), 0.1, one))
        calls.append(((x1[["p"]], other, pd.Series([0.1], index=["y"])), 0.1, one))
    with option_context("future.match_labels", match_labels):
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            for args, value, cols in calls:
                expected = func(COLUMN_DATA[:, cols], COLUMN_DATA2[:, cols], value)
                assert_allclose(_flat(func(*args)), _flat(expected), rtol=1e-13)


def test_ttest_ztest_mean_zero_variance():
    d = DescrStatsW(np.ones(5))
    for func in (d.ttest_mean, d.ztest_mean):
        with np.errstate(divide="ignore", invalid="ignore"):
            stat, pvalue = func(0)[:2]
        assert stat == np.inf
        assert pvalue == 0


@pytest.mark.parametrize("nobs2", [1, 5])
def test_compare_means_one_observation(nobs2):
    d1, d2 = DescrStatsW(np.array([1.0])), DescrStatsW(np.arange(nobs2) + 2.0)
    cm = CompareMeans(d1, d2)
    with np.errstate(divide="ignore", invalid="ignore"):
        assert np.isnan(cm.std_meandiff_separatevar)
        assert np.isnan(cm.dof_satt())
        assert np.isnan(cm.ttest_ind()[0]) == (nobs2 == 1)


def test_test_methods_list_values():
    # scalar statistics are compared to a sequence of values
    rng = np.random.default_rng(0)
    d1, d2 = DescrStatsW(rng.normal(size=20)), DescrStatsW(rng.normal(size=25))
    cm = CompareMeans(d1, d2)
    for func in (d1.ttest_mean, d1.ztest_mean, cm.ttest_ind, cm.ztest_ind):
        result = func(value=[0.0, 0.1])[0]
        assert_allclose(result, [func(value=0.0)[0], func(value=0.1)[0]])
    for func in (d1.ttost_mean, d1.ztost_mean, cm.ttost_ind, cm.ztost_ind):
        result = func([-1.0, -2.0], [1.0, 2.0])[0]
        assert_allclose(result, [func(-1.0, 1.0)[0], func(-2.0, 2.0)[0]])


def test_scalar_statistics_are_float():
    x = np.random.default_rng(0).normal(size=20)
    for data in (x, x[:, None]):
        d = DescrStatsW(data)
        for name in ("sum_weights", "nobs"):
            assert is_python_float(getattr(d, name)), name
    d = DescrStatsW(x)
    for name in ("sum", "mean", "var", "std", "std_mean", "sumsquares"):
        assert is_python_float(getattr(d, name)), name


class TestCompareMeansSummaryNames:
    # GH 4774

    @classmethod
    def setup_class(cls):
        rng = np.random.default_rng(4774)
        cls.x1 = rng.normal(size=(15, 2))
        cls.x2 = rng.normal(size=(20, 2))
        cls.df1 = pd.DataFrame(cls.x1, columns=["Age", "Income"])
        cls.df2 = pd.DataFrame(cls.x2, columns=["Age", "Income"])

    @staticmethod
    def _names(smry):
        return [row[0] for row in smry.data[1:]]

    def _check(self, data1, data2, expected):
        smry = CompareMeans.from_data(data1, data2).summary()
        assert self._names(smry) == expected
        # only the names differ from the summary for arrays
        smry_np = CompareMeans.from_data(
            np.asarray(data1), np.asarray(data2)
        ).summary()
        assert self._names(smry_np) == [
            f"subset #{ii + 1}" for ii in range(len(expected))
        ]
        assert [row[1:] for row in smry.data] == [row[1:] for row in smry_np.data]

    def test_same_names(self):
        self._check(self.df1, self.df2, ["Age", "Income"])
        # the typical case, one variable in two groups
        self._check(self.df1["Age"], self.df2["Age"], ["Age"])

    def test_different_names(self):
        df2 = self.df2.rename(columns={"Income": "Salary"})
        self._check(self.df1, df2, ["Age", "Income - Salary"])
        self._check(self.df1["Age"], self.df2["Income"], ["Age - Income"])

    def test_compared_by_position(self):
        df2 = self.df2[["Income", "Age"]]
        self._check(self.df1, df2, ["Age - Income", "Income - Age"])

    def test_broadcast(self):
        expected = ["Age", "Income - Age"]
        for data2 in (self.df2["Age"], self.df2[["Age"]]):
            self._check(self.df1, data2, expected)
        self._check(self.df1["Age"], self.df2, ["Age", "Age - Income"])

    def test_missing_names(self):
        expected = ["subset #1", "subset #2"]
        self._check(self.df1, self.x2, expected)
        self._check(self.x1, self.df2, expected)
        # default labels of pandas are not names
        self._check(pd.DataFrame(self.x1), pd.DataFrame(self.x2), expected)
        self._check(pd.Series(self.x1[:, 0]), self.df2["Age"], expected[:1])

    def test_not_string(self):
        # 0 is a name
        ser1, ser2 = self.df1["Age"].rename(0), self.df2["Age"].rename(1)
        self._check(ser1, ser2, ["0 - 1"])
        columns = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)])
        self._check(
            self.df1.set_axis(columns, axis=1),
            self.df2.set_axis(columns, axis=1),
            ["('a', 1)", "('b', 2)"],
        )

    def test_value_adds_rows(self):
        # one comparison with several values under the null
        cm = CompareMeans.from_data(self.df1["Age"], self.df2["Age"])
        assert cm._get_names(2) == ["subset #1", "subset #2"]

    @pytest.mark.parametrize("use_t", [True, False])
    def test_other_constructors(self, use_t):
        d1, d2 = DescrStatsW(self.df1), DescrStatsW(self.df2)
        for cm in (CompareMeans(d1, d2), d1.get_compare(d2), d1.get_compare(self.df2)):
            assert self._names(cm.summary(use_t=use_t)) == ["Age", "Income"]

    def test_xname(self):
        for data in ((self.df1, self.df2), (self.x1, self.x2)):
            cm = CompareMeans.from_data(*data)
            for xname in (["a", "b"], ("a", "b"), np.array(["a", "b"]), self.df1.columns):
                assert self._names(cm.summary(xname=xname)) == list(xname)

    @pytest.mark.parametrize(
        "xname",
        [5, "ab", [1, 2], ["a", None], {"a": 1, "b": 2}, {"a", "b"}, iter("ab")],
        ids=["int", "str", "list_int", "list_none", "dict", "set", "iterator"],
    )
    def test_xname_wrong_type(self, xname):
        cm = CompareMeans.from_data(self.df1, self.df2)
        with pytest.raises(TypeError, match="xname must be a sequence of str"):
            cm.summary(xname=xname)

    @pytest.mark.parametrize("xname", [[], ["a"], ["a", "b", "c"]])
    def test_xname_wrong_length(self, xname):
        cm = CompareMeans.from_data(self.df1, self.df2)
        msg = f"xname must have one name for each row, 2, but has {len(xname)}"
        with pytest.raises(ValueError, match=msg):
            cm.summary(xname=xname)

    def test_latex(self):
        ser1, ser2 = self.df1["Age"].rename("log_age"), self.df2["Age"].rename("log_age")
        latex = CompareMeans.from_data(ser1, ser2).summary().as_latex_tabular()
        assert r"log\_age" in latex


@pytest.mark.parametrize("return_pandas", [True, False])
def test_quantile_probs_rounding_below_zero_deprecated(return_pandas):
    d = DescrStatsW([3.0, 1.0, 2.0], weights=[1.0, 2.0, 1.0])
    prob = 1 - np.sum([0.1] * 10) - 2e-16
    assert prob < 0
    with pytest.warns(FutureWarning, match="probs below 0"):
        res = d.quantile([prob, 0.5], return_pandas=return_pandas)
    expected = d.quantile([0, 0.5], return_pandas=return_pandas)
    assert_allclose(res, expected, rtol=1e-15)
    with pytest.raises(ValueError, match="probs must be in the range"):
        d.quantile(-1e-8)
    # a zero weight on the smallest value: the quantile of 0 is 1.5, not 1
    d = DescrStatsW([1.0, 2.0, 3.0], weights=[0, 1, 1])
    with pytest.warns(FutureWarning, match="probs below 0"):
        res = d.quantile(-1e-10, return_pandas=return_pandas)
    assert_allclose(res, d.quantile(0, return_pandas=return_pandas), rtol=1e-15)
    assert_allclose(res, [1.5], rtol=1e-15)
