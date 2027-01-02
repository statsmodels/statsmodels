# pylint: disable=W0231, W0142
"""Tests for statistical power calculations

Note:
    tests for chisquare power are in test_gof.py

Created on Sat Mar 09 08:44:49 2013

Author: Josef Perktold
"""

from statsmodels.compat.python import PYTHON_IMPL_WASM
from statsmodels.compat.scipy import SP_LT_115

import copy
import warnings

import numpy as np
from numpy.testing import (
    assert_allclose,
    assert_almost_equal,
    assert_array_equal,
    assert_equal,
)
import pandas as pd
import pytest
from scipy import integrate, stats

from statsmodels import option_context
import statsmodels.stats.power as smp
from statsmodels.stats.tests.results import results_ttest_power_het
from statsmodels.stats.tests.test_weightstats import Holder
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    HypothesisTestWarning,
    LabelMatchingWarning,
    ValueWarning,
)
from statsmodels.tools.testing import warns_or_none

# The noncentral t distribution of SciPy on WASM is accurate to about 1e-6
# (relative), which is far from the 1e-12 of the other platforms
NCT_RTOL = 1e-5 if (PYTHON_IMPL_WASM or SP_LT_115) else 1e-7
POWER_RTOL = 1e-6 if (PYTHON_IMPL_WASM or SP_LT_115) else 1e-9

try:
    import matplotlib.pyplot as plt
except ImportError:
    pass


class CheckPowerMixin:

    def test_power(self):
        # test against R results
        kwds = copy.copy(self.kwds)
        del kwds["power"]
        kwds.update(self.kwds_extra)
        if hasattr(self, "decimal"):
            decimal = self.decimal
        else:
            decimal = 6
        res1 = self.cls()
        assert_almost_equal(res1.power(**kwds), self.res2.power, decimal=decimal)

    # @pytest.mark.xfail(strict=True)
    def test_positional(self):

        res1 = self.cls()

        kwds = copy.copy(self.kwds)
        del kwds["power"]
        kwds.update(self.kwds_extra)

        # positional args
        if hasattr(self, "args_names"):
            args_names = self.args_names
        else:
            nobs_ = "nobs" if "nobs" in kwds else "nobs1"
            args_names = ["effect_size", nobs_, "alpha"]

        # pop positional args
        args = [kwds.pop(arg) for arg in args_names]

        if hasattr(self, "decimal"):
            decimal = self.decimal
        else:
            decimal = 6

        res = res1.power(*args, **kwds)
        assert_almost_equal(res, self.res2.power, decimal=decimal)

    def test_roots(self):
        kwds = copy.copy(self.kwds)
        kwds.update(self.kwds_extra)
        # kwds_extra are used as argument, but not as target for root
        for key in self.kwds:
            value = kwds[key]
            kwds[key] = None
            try:
                result = self.cls().solve_power(**kwds)
            except Exception as exc:
                msg = (
                    f"class: {self.__class__.__name__}, key: {key}, "
                    f"value: {value}, kwds: {kwds}"
                )
                raise AssertionError(msg) from exc
            assert_allclose(result, value, rtol=0.001, err_msg=key + " failed")
            # yield can be used to investigate specific errors
            # yield assert_allclose, result, value, 0.001, 0, key+' failed'
            kwds[key] = value  # reset dict

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_power_plot(self, close_figures):
        if self.cls in [smp.FTestPower, smp.FTestPowerF2]:
            pytest.skip("needs the df of the constraints, see test_ftest_plot_power")
        fig = plt.figure()
        ax = fig.add_subplot(2, 1, 1)
        fig = self.cls().plot_power(
            dep_var="nobs",
            nobs=np.arange(2, 100),
            effect_size=np.array([0.1, 0.2, 0.3, 0.5, 1]),
            # alternative='larger',
            ax=ax,
            title="Power of t-Test",
            **self.kwds_extra,
        )
        ax = fig.add_subplot(2, 1, 2)
        self.cls().plot_power(
            dep_var="es",
            nobs=np.array([10, 20, 30, 50, 70, 100]),
            effect_size=np.linspace(0.01, 2, 51),
            # alternative='larger',
            ax=ax,
            title="",
            **self.kwds_extra,
        )


# ''' test cases
# one sample
#               two-sided one-sided
# large power     OneS1      OneS3
# small power     OneS2      OneS4
#
# two sample
#               two-sided one-sided
# large power     TwoS1       TwoS3
# small power     TwoS2       TwoS4
# small p, ratio  TwoS4       TwoS5
# '''


class TestTTPowerOneS1(CheckPowerMixin):

    @classmethod
    def setup_class(cls):

        # > p = pwr.t.test(d=1,n=30,sig.level=0.05,type="two.sample",alternative="two.sided")
        # > cat_items(p, prefix='tt_power2_1.')
        res2 = Holder()
        res2.n = 30
        res2.d = 1
        res2.sig_level = 0.05
        res2.power = 0.9995636009612725
        res2.alternative = "two.sided"
        res2.note = "NULL"
        res2.method = "One-sample t test power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
        }
        cls.kwds_extra = {}
        cls.cls = smp.TTestPower


class TestTTPowerOneS2(CheckPowerMixin):
    # case with small power

    @classmethod
    def setup_class(cls):

        res2 = Holder()
        # > p = pwr.t.test(d=0.2,n=20,sig.level=0.05,type="one.sample",alternative="two.sided")
        # > cat_items(p, "res2.")
        res2.n = 20
        res2.d = 0.2
        res2.sig_level = 0.05
        res2.power = 0.1359562887679666
        res2.alternative = "two.sided"
        res2.note = """NULL"""
        res2.method = "One-sample t test power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
        }
        cls.kwds_extra = {}
        cls.cls = smp.TTestPower


class TestTTPowerOneS3(CheckPowerMixin):

    @classmethod
    def setup_class(cls):

        res2 = Holder()
        # > p = pwr.t.test(d=1,n=30,sig.level=0.05,type="one.sample",alternative="greater")
        # > cat_items(p, prefix='tt_power1_1g.')
        res2.n = 30
        res2.d = 1
        res2.sig_level = 0.05
        res2.power = 0.999892010204909
        res2.alternative = "greater"
        res2.note = "NULL"
        res2.method = "One-sample t test power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
        }
        cls.kwds_extra = {"alternative": "larger"}
        cls.cls = smp.TTestPower


class TestTTPowerOneS4(CheckPowerMixin):

    @classmethod
    def setup_class(cls):

        res2 = Holder()
        # > p = pwr.t.test(d=0.05,n=20,sig.level=0.05,type="one.sample",alternative="greater")
        # > cat_items(p, "res2.")
        res2.n = 20
        res2.d = 0.05
        res2.sig_level = 0.05
        res2.power = 0.0764888785042198
        res2.alternative = "greater"
        res2.note = """NULL"""
        res2.method = "One-sample t test power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
        }
        cls.kwds_extra = {"alternative": "larger"}
        cls.cls = smp.TTestPower


class TestTTPowerOneS5(CheckPowerMixin):
    # case one-sided less, not implemented yet

    @classmethod
    def setup_class(cls):

        res2 = Holder()
        # > p = pwr.t.test(d=0.2,n=20,sig.level=0.05,type="one.sample",alternative="less")
        # > cat_items(p, "res2.")
        res2.n = 20
        res2.d = 0.2
        res2.sig_level = 0.05
        res2.power = 0.006063932667926375
        res2.alternative = "less"
        res2.note = """NULL"""
        res2.method = "One-sample t test power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
        }
        cls.kwds_extra = {"alternative": "smaller"}
        cls.cls = smp.TTestPower


class TestTTPowerOneS6(CheckPowerMixin):
    # case one-sided less, negative effect size, not implemented yet

    @classmethod
    def setup_class(cls):

        res2 = Holder()
        # > p = pwr.t.test(d=-0.2,n=20,sig.level=0.05,type="one.sample",alternative="less")
        # > cat_items(p, "res2.")
        res2.n = 20
        res2.d = -0.2
        res2.sig_level = 0.05
        res2.power = 0.21707518167191
        res2.alternative = "less"
        res2.note = """NULL"""
        res2.method = "One-sample t test power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
        }
        cls.kwds_extra = {"alternative": "smaller"}
        cls.cls = smp.TTestPower


class TestTTPowerTwoS1(CheckPowerMixin):

    @classmethod
    def setup_class(cls):

        # > p = pwr.t.test(d=1,n=30,sig.level=0.05,type="two.sample",alternative="two.sided")
        # > cat_items(p, prefix='tt_power2_1.')
        res2 = Holder()
        res2.n = 30
        res2.d = 1
        res2.sig_level = 0.05
        res2.power = 0.967708258242517
        res2.alternative = "two.sided"
        res2.note = "n is number in *each* group"
        res2.method = "Two-sample t test power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs1": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
            "ratio": 1,
        }
        cls.kwds_extra = {}
        cls.cls = smp.TTestIndPower


class TestTTPowerTwoS2(CheckPowerMixin):

    @classmethod
    def setup_class(cls):

        res2 = Holder()
        # > p = pwr.t.test(d=0.1,n=20,sig.level=0.05,type="two.sample",alternative="two.sided")
        # > cat_items(p, "res2.")
        res2.n = 20
        res2.d = 0.1
        res2.sig_level = 0.05
        res2.power = 0.06095912465411235
        res2.alternative = "two.sided"
        res2.note = "n is number in *each* group"
        res2.method = "Two-sample t test power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs1": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
            "ratio": 1,
        }
        cls.kwds_extra = {}
        cls.cls = smp.TTestIndPower


class TestTTPowerTwoS3(CheckPowerMixin):

    @classmethod
    def setup_class(cls):

        res2 = Holder()
        # > p = pwr.t.test(d=1,n=30,sig.level=0.05,type="two.sample",alternative="greater")
        # > cat_items(p, prefix='tt_power2_1g.')
        res2.n = 30
        res2.d = 1
        res2.sig_level = 0.05
        res2.power = 0.985459690251624
        res2.alternative = "greater"
        res2.note = "n is number in *each* group"
        res2.method = "Two-sample t test power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs1": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
            "ratio": 1,
        }
        cls.kwds_extra = {"alternative": "larger"}
        cls.cls = smp.TTestIndPower


class TestTTPowerTwoS4(CheckPowerMixin):
    # case with small power

    @classmethod
    def setup_class(cls):

        res2 = Holder()
        # > p = pwr.t.test(d=0.01,n=30,sig.level=0.05,type="two.sample",alternative="greater")
        # > cat_items(p, "res2.")
        res2.n = 30
        res2.d = 0.01
        res2.sig_level = 0.05
        res2.power = 0.0540740302835667
        res2.alternative = "greater"
        res2.note = "n is number in *each* group"
        res2.method = "Two-sample t test power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs1": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
        }
        cls.kwds_extra = {"alternative": "larger"}
        cls.cls = smp.TTestIndPower


class TestTTPowerTwoS5(CheckPowerMixin):
    # case with unequal n, ratio>1

    @classmethod
    def setup_class(cls):

        res2 = Holder()
        # > p = pwr.t2n.test(d=0.1,n1=20, n2=30,sig.level=0.05,alternative="two.sided")
        # > cat_items(p, "res2.")
        res2.n1 = 20
        res2.n2 = 30
        res2.d = 0.1
        res2.sig_level = 0.05
        res2.power = 0.0633081832564667
        res2.alternative = "two.sided"
        res2.method = "t test power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs1": res2.n1,
            "alpha": res2.sig_level,
            "power": res2.power,
            "ratio": 1.5,
        }
        cls.kwds_extra = {"alternative": "two-sided"}
        cls.cls = smp.TTestIndPower


class TestTTPowerTwoS6(CheckPowerMixin):
    # case with unequal n, ratio>1

    @classmethod
    def setup_class(cls):

        res2 = Holder()
        # > p = pwr.t2n.test(d=0.1,n1=20, n2=30,sig.level=0.05,alternative="greater")
        # > cat_items(p, "res2.")
        res2.n1 = 20
        res2.n2 = 30
        res2.d = 0.1
        res2.sig_level = 0.05
        res2.power = 0.09623589080917805
        res2.alternative = "greater"
        res2.method = "t test power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs1": res2.n1,
            "alpha": res2.sig_level,
            "power": res2.power,
            "ratio": 1.5,
        }
        cls.kwds_extra = {"alternative": "larger"}
        cls.cls = smp.TTestIndPower


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_power_plot_alpha(close_figures):
    # one line per nobs with alpha on the horizontal axis
    # R 4.6.2, pwr 1.3-0,
    # pwr.t.test(n = n, d = 0.5, sig.level = alpha, type = "two.sample")$power
    alpha = np.array([0.01, 0.1])
    expected = {
        10: [0.0599219220191196, 0.288004402608513],
        20: [0.14395508348645, 0.464065295964008],
    }
    fig = smp.TTestIndPower().plot_power(
        dep_var="alpha", nobs=np.array([10, 20]), effect_size=0.5, alpha=alpha
    )
    ax = fig.axes[0]
    assert ax.get_title() == "Power of Test"
    assert ax.get_xlabel() == "alpha"
    lines = ax.get_lines()
    assert [line.get_label() for line in lines] == ["N=10.00", "N=20.00"]
    for line, nobs in zip(lines, [10, 20], strict=True):
        assert_allclose(line.get_xdata(), alpha, rtol=1e-15)
        assert_allclose(line.get_ydata(), expected[nobs], rtol=POWER_RTOL)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_power_plot_invalid_dep_var(close_figures):
    with pytest.raises(ValueError, match="depvar not implemented"):
        smp.TTestIndPower().plot_power(
            dep_var="power", nobs=np.array([10, 20]), effect_size=0.5
        )


def test_normal_power_explicit():
    # a few initial test cases for NormalIndPower
    d = 0.3
    nobs = 80
    res1 = smp.normal_power(d, nobs / 2.0, 0.05)
    res2 = smp.NormalIndPower().power(d, nobs, 0.05)
    res3 = smp.NormalIndPower().solve_power(
        effect_size=0.3, nobs1=80, alpha=0.05, power=None
    )
    res_R = 0.475100870572638
    assert_almost_equal(res1, res_R, decimal=13)
    assert_almost_equal(res2, res_R, decimal=13)
    assert_almost_equal(res3, res_R, decimal=13)

    norm_pow = smp.normal_power(-0.01, nobs / 2.0, 0.05)
    norm_pow_R = 0.05045832927039234
    # value from R: >pwr.2p.test(h=0.01,n=80,sig.level=0.05,alternative="two.sided")
    assert_almost_equal(norm_pow, norm_pow_R, decimal=11)

    norm_pow = smp.NormalIndPower().power(0.01, nobs, 0.05, alternative="larger")
    norm_pow_R = 0.056869534873146124
    # value from R: >pwr.2p.test(h=0.01,n=80,sig.level=0.05,alternative="greater")
    assert_almost_equal(norm_pow, norm_pow_R, decimal=11)

    # Note: negative effect size is same as switching one-sided alternative
    # TODO: should I switch to larger/smaller instead of "one-sided" options
    norm_pow = smp.NormalIndPower().power(-0.01, nobs, 0.05, alternative="larger")
    norm_pow_R = 0.0438089705093578
    # value from R: >pwr.2p.test(h=0.01,n=80,sig.level=0.05,alternative="less")
    assert_almost_equal(norm_pow, norm_pow_R, decimal=11)


class TestNormalIndPower1(CheckPowerMixin):

    @classmethod
    def setup_class(cls):
        # > example from above
        # results copied not directly from R
        res2 = Holder()
        res2.n = 80
        res2.d = 0.3
        res2.sig_level = 0.05
        res2.power = 0.475100870572638
        res2.alternative = "two.sided"
        res2.note = "NULL"
        res2.method = "two sample power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs1": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
            "ratio": 1,
        }
        cls.kwds_extra = {}
        cls.cls = smp.NormalIndPower


class TestNormalIndPower2(CheckPowerMixin):

    @classmethod
    def setup_class(cls):
        res2 = Holder()
        # > np = pwr.2p.test(h=0.01,n=80,sig.level=0.05,alternative="less")
        # > cat_items(np, "res2.")
        res2.h = 0.01
        res2.n = 80
        res2.sig_level = 0.05
        res2.power = 0.0438089705093578
        res2.alternative = "less"
        res2.method = (
            "Difference of proportion power calculation for binomial distribution "
            "(arcsine transformation)"
        )
        res2.note = "same sample sizes"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.h,
            "nobs1": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
            "ratio": 1,
        }
        cls.kwds_extra = {"alternative": "smaller"}
        cls.cls = smp.NormalIndPower


class TestNormalIndPower_onesamp1(CheckPowerMixin):

    @classmethod
    def setup_class(cls):
        # forcing one-sample by using ratio=0
        # > example from above
        # results copied not directly from R
        res2 = Holder()
        res2.n = 40
        res2.d = 0.3
        res2.sig_level = 0.05
        res2.power = 0.475100870572638
        res2.alternative = "two.sided"
        res2.note = "NULL"
        res2.method = "two sample power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs1": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
        }
        # keyword for which we do not look for root:
        cls.kwds_extra = {"ratio": 0}

        cls.cls = smp.NormalIndPower


class TestNormalIndPower_onesamp2(CheckPowerMixin):
    # Note: same power as two sample case with twice as many observations

    @classmethod
    def setup_class(cls):
        # forcing one-sample by using ratio=0
        res2 = Holder()
        # > np = pwr.norm.test(d=0.01,n=40,sig.level=0.05,alternative="less")
        # > cat_items(np, "res2.")
        res2.d = 0.01
        res2.n = 40
        res2.sig_level = 0.05
        res2.power = 0.0438089705093578
        res2.alternative = "less"
        res2.method = (
            "Mean power calculation for normal distribution with known variance"
        )

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.d,
            "nobs1": res2.n,
            "alpha": res2.sig_level,
            "power": res2.power,
        }
        # keyword for which we do not look for root:
        cls.kwds_extra = {"ratio": 0, "alternative": "smaller"}

        cls.cls = smp.NormalIndPower


class TestChisquarePower(CheckPowerMixin):

    @classmethod
    def setup_class(cls):
        # one example from test_gof, results_power
        res2 = Holder()
        res2.w = 0.1
        res2.N = 5
        res2.df = 4
        res2.sig_level = 0.05
        res2.power = 0.05246644635810126
        res2.method = "Chi squared power calculation"
        res2.note = "N is the number of observations"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.w,
            "nobs": res2.N,
            "alpha": res2.sig_level,
            "power": res2.power,
        }
        # keyword for which we do not look for root:
        # solving for n_bins does not work, will not be used in regular usage
        cls.kwds_extra = {"n_bins": res2.df + 1}

        cls.cls = smp.GofChisquarePower

    def test_positional(self):

        res1 = self.cls()
        args_names = ["effect_size", "nobs", "alpha", "n_bins"]
        kwds = copy.copy(self.kwds)
        del kwds["power"]
        kwds.update(self.kwds_extra)
        args = [kwds[arg] for arg in args_names]
        if hasattr(self, "decimal"):
            decimal = self.decimal  # pylint: disable-msg=E1101
        else:
            decimal = 6
        assert_almost_equal(res1.power(*args), self.res2.power, decimal=decimal)


def test_ftest_power():
    # equivalence ftest, ttest

    for alpha in [0.01, 0.05, 0.1, 0.20, 0.50]:
        res0 = smp.ttest_power(0.01, 200, alpha)
        res1 = smp.ftest_power(0.01, 199, 1, alpha=alpha, ncc=0)
        assert_almost_equal(res1, res0, decimal=6)

    # example from Gplus documentation F-test ANOVA
    # Total sample size:200
    # Effect size "f":0.25
    # Beta/alpha ratio:1
    # Result:
    # Alpha:0.1592
    # Power (1-beta):0.8408
    # Critical F:1.4762
    # Lambda: 12.50000
    res1 = smp.ftest_anova_power(0.25, 200, 0.1592, k_groups=10)
    res0 = 0.8408
    assert_almost_equal(res1, res0, decimal=4)

    # TODO: no class yet
    # examples against R::pwr
    res2 = Holder()
    # > rf = pwr.f2.test(u=5, v=199, f2=0.1**2, sig.level=0.01)
    # > cat_items(rf, "res2.")
    res2.u = 5
    res2.v = 199
    res2.f2 = 0.01
    res2.sig_level = 0.01
    res2.power = 0.0494137732920332
    res2.method = "Multiple regression power calculation"

    res1 = smp.ftest_power(
        np.sqrt(res2.f2), res2.v, res2.u, alpha=res2.sig_level, ncc=1
    )
    assert_almost_equal(res1, res2.power, decimal=5)

    res2 = Holder()
    # > rf = pwr.f2.test(u=5, v=199, f2=0.3**2, sig.level=0.01)
    # > cat_items(rf, "res2.")
    res2.u = 5
    res2.v = 199
    res2.f2 = 0.09
    res2.sig_level = 0.01
    res2.power = 0.7967191006290872
    res2.method = "Multiple regression power calculation"

    res1 = smp.ftest_power(
        np.sqrt(res2.f2), res2.v, res2.u, alpha=res2.sig_level, ncc=1
    )
    assert_almost_equal(res1, res2.power, decimal=5)

    res2 = Holder()
    # > rf = pwr.f2.test(u=5, v=19, f2=0.3**2, sig.level=0.1)
    # > cat_items(rf, "res2.")
    res2.u = 5
    res2.v = 19
    res2.f2 = 0.09
    res2.sig_level = 0.1
    res2.power = 0.235454222377575
    res2.method = "Multiple regression power calculation"

    res1 = smp.ftest_power(
        np.sqrt(res2.f2), res2.v, res2.u, alpha=res2.sig_level, ncc=1
    )
    assert_almost_equal(res1, res2.power, decimal=5)


@pytest.mark.parametrize(
    "nobs, k_groups, power, expected",
    [
        (4, 2, 0.8, 2.82674463057855),
        (4, 2, 0.99, 4.83251637002921),
        (10, 2, 0.9, 1.17397556199534),
        (12, 3, 0.8, 1.06863428482254),
        (40, 4, 0.8, 0.551325913517358),
    ],
)
def test_ftest_anova_solve_effect_size(nobs, k_groups, power, expected):
    # Cohen's f is not bounded by 1, effect sizes above 1 raised a ValueError
    # R 4.6.2, pwr 1.3-0, with n = nobs / k_groups per group; the default
    # tolerance of pwr.anova.test(..., power = 0.9)$f is only about 1e-5:
    # f <- function(x) pwr.anova.test(k = 2, n = 5, f = x,
    #                                 sig.level = 0.05)$power - 0.9
    # uniroot(f, c(0.01, 10), tol = 1e-13)$root
    es = smp.FTestAnovaPower().solve_power(
        effect_size=None, nobs=nobs, alpha=0.05, power=power, k_groups=k_groups
    )
    # brentq's default xtol is 2e-12. The noncentral F cdf of scipy 1.18 is
    # accurate to about 1e-10, but in scipy 1.12 and older only to about 1e-6,
    # which moves the root by up to 2e-5.
    assert_allclose(es, expected, rtol=5e-5)
    assert_allclose(
        smp.ftest_anova_power(es, nobs, 0.05, k_groups=k_groups), power, rtol=1e-8
    )


def test_ftest_anova_solve_effect_size_no_solution():
    # the power is at least alpha for any effect size, as documented, nan is
    # returned with a ConvergenceWarning; brentq raised a ValueError
    with pytest.warns(ConvergenceWarning, match="no solution for the effect size"):
        es = smp.FTestAnovaPower().solve_power(
            effect_size=None, nobs=40, alpha=0.05, power=0.04, k_groups=4
        )
    assert np.isnan(es)


# class based version of two above test for Ftest
class TestFtestAnovaPower(CheckPowerMixin):

    @classmethod
    def setup_class(cls):
        res2 = Holder()
        # example from Gplus documentation F-test ANOVA
        # Total sample size:200
        # Effect size "f":0.25
        # Beta/alpha ratio:1
        # Result:
        # Alpha:0.1592
        # Power (1-beta):0.8408
        # Critical F:1.4762
        # Lambda: 12.50000
        # converted to res2 by hand
        res2.f = 0.25
        res2.n = 200
        res2.k = 10
        res2.alpha = 0.1592
        res2.power = 0.8408
        res2.method = "Multiple regression power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.f,
            "nobs": res2.n,
            "alpha": res2.alpha,
            "power": res2.power,
        }
        # keyword for which we do not look for root:
        # solving for n_bins does not work, will not be used in regular usage
        cls.kwds_extra = {"k_groups": res2.k}  # rootfinding does not work
        # cls.args_names = ['effect_size','nobs', 'alpha']#, 'k_groups']
        cls.cls = smp.FTestAnovaPower
        # precision for test_power
        cls.decimal = 4


def test_ftest_anova_solve_power_k_groups():
    # k_groups is not one of the documented targets and has no start value,
    # the default start value is used with a warning
    # R 4.6.2, pwr 1.3-0, with n per group = nobs / k:
    # f <- function(k) pwr.anova.test(k = k, n = 60 / k, f = 0.3,
    #                                 sig.level = 0.05)$power - 0.5
    # uniroot(f, c(2, 10), tol = 1e-12)$root = 3.16948069910543
    with pytest.warns(ValueWarning, match="using default start_value for k_groups"):
        k_groups = smp.FTestAnovaPower().solve_power(
            effect_size=0.3, nobs=60, alpha=0.05, power=0.5, k_groups=None
        )
    # the expanding bracket search stops at its default xtol of 1e-5, and the
    # noncentral F cdf of scipy 1.12 and older is only accurate to about 1e-6
    assert_allclose(k_groups, 3.16948069910543, rtol=1e-4)


class TestFtestPower(CheckPowerMixin):

    @classmethod
    def setup_class(cls):
        res2 = Holder()
        # > rf = pwr.f2.test(u=5, v=19, f2=0.3**2, sig.level=0.1)
        # > cat_items(rf, "res2.")
        res2.u = 5
        res2.v = 19
        res2.f2 = 0.09
        res2.sig_level = 0.1
        res2.power = 0.235454222377575
        res2.method = "Multiple regression power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": np.sqrt(res2.f2),
            "df_num": res2.v,
            "df_denom": res2.u,
            "alpha": res2.sig_level,
            "power": res2.power,
        }
        # keyword for which we do not look for root:
        # solving for n_bins does not work, will not be used in regular usage
        cls.kwds_extra = {}
        cls.args_names = ["effect_size", "df_num", "df_denom", "alpha"]
        cls.cls = smp.FTestPower
        # precision for test_power
        cls.decimal = 5

    def test_kwargs(self):

        with pytest.warns(UserWarning, match="nobs is not use"):
            smp.FTestPower().solve_power(
                effect_size=0.3, alpha=0.1, power=0.9, df_denom=2, nobs=None
            )

        with pytest.raises(ValueError):
            smp.FTestPower().solve_power(
                effect_size=0.3, alpha=0.1, power=0.9, df_denom=2, junk=3
            )


class TestFtestPowerF2(CheckPowerMixin):

    @classmethod
    def setup_class(cls):
        res2 = Holder()
        # > rf = pwr.f2.test(u=5, v=19, f2=0.3**2, sig.level=0.1)
        # > cat_items(rf, "res2.")
        res2.u = 5
        res2.v = 19
        res2.f2 = 0.09
        res2.sig_level = 0.1
        res2.power = 0.235454222377575
        res2.method = "Multiple regression power calculation"

        cls.res2 = res2
        cls.kwds = {
            "effect_size": res2.f2,
            "df_num": res2.u,
            "df_denom": res2.v,
            "alpha": res2.sig_level,
            "power": res2.power,
        }
        # keyword for which we do not look for root:
        # solving for n_bins does not work, will not be used in regular usage
        cls.kwds_extra = {}
        cls.args_names = ["effect_size", "df_num", "df_denom", "alpha"]
        cls.cls = smp.FTestPowerF2
        # precision for test_power
        cls.decimal = 5


# class, name of the df of the constraints, power of f2 used as effect size
FTEST_PLOT_CASES = [(smp.FTestPower, "df_denom", 0.5), (smp.FTestPowerF2, "df_num", 1)]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("box", [list, np.array, pd.Series])
@pytest.mark.parametrize("cls, df_name, exponent", FTEST_PLOT_CASES)
def test_ftest_plot_power(close_figures, cls, df_name, exponent, box):
    # GH 8403
    # > pwr.f2.test(u=5, v=19, f2=0.3**2, sig.level=0.1), nobs = u + v + 1
    power_r = 0.235454222377575
    effect_size = np.array([0.02, 0.09]) ** exponent
    kwds = {df_name: 5}

    fig = cls().plot_power(
        nobs=box([15, 25, 40]), effect_size=box(effect_size), alpha=0.1, **kwds
    )
    ax = fig.axes[0]
    assert ax.get_xlabel() == "Number of Observations"
    assert len(ax.lines) == 2
    assert_allclose(ax.lines[1].get_xdata(), [15, 25, 40])
    assert_allclose(ax.lines[1].get_ydata()[1], power_r, rtol=1e-5)

    fig = cls().plot_power(
        "es", nobs=box([15, 25]), effect_size=box(effect_size), alpha=0.1, **kwds
    )
    ax = fig.axes[0]
    assert [line.get_label() for line in ax.lines] == ["N=15.00", "N=25.00"]
    assert_allclose(ax.lines[1].get_xdata(), effect_size)
    assert_allclose(ax.lines[1].get_ydata()[1], power_r, rtol=1e-5)

    fig = cls().plot_power(
        "alpha",
        nobs=box([15, 25]),
        effect_size=effect_size[1],
        alpha=box([0.05, 0.1]),
        **kwds,
    )
    ax = fig.axes[0]
    assert_allclose(ax.lines[1].get_xdata(), [0.05, 0.1])
    assert_allclose(ax.lines[1].get_ydata()[1], power_r, rtol=1e-5)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("cls, df_name, exponent", FTEST_PLOT_CASES)
def test_ftest_plot_power_ncc(close_figures, cls, df_name, exponent):
    # without correction nobs is the sum of both df, 3 + 20
    ax = plt.figure().add_subplot()
    fig = cls().plot_power(
        nobs=[23], effect_size=[0.09**exponent], ax=ax, title="", ncc=0, **{df_name: 3}
    )
    assert fig is ax.figure
    assert ax.get_title() == ""
    expected = smp.ftest_power_f2(0.09, 3, 20, 0.05, ncc=0)
    assert_allclose(ax.lines[0].get_ydata(), expected, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("cls, df_name, exponent", FTEST_PLOT_CASES)
def test_ftest_plot_power_invalid(close_figures, cls, df_name, exponent):
    # nobs = 6 leaves no degrees of freedom for the residuals
    with pytest.raises(
        ValueError, match=rf"nobs must be finite and larger than {df_name} \+ ncc, 6"
    ):
        cls().plot_power(nobs=np.arange(6, 10), effect_size=[0.3], **{df_name: 5})
    with pytest.raises(TypeError, match=df_name):
        cls().plot_power(nobs=np.arange(10, 20), effect_size=[0.3])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "name, value, error",
    [
        ("df", "2", TypeError),
        ("df", None, TypeError),
        ("df", np.nan, ValueError),
        ("df", np.inf, ValueError),
        ("df", 0, ValueError),
        ("df", -1, ValueError),
        ("ncc", "1", TypeError),
        ("ncc", np.nan, ValueError),
        ("nobs", None, TypeError),
        ("nobs", [20, np.nan], ValueError),
        ("nobs", [20, np.inf], ValueError),
    ],
)
@pytest.mark.parametrize("cls, df_name, exponent", FTEST_PLOT_CASES)
def test_ftest_plot_power_validation(
    close_figures, cls, df_name, exponent, name, value, error
):
    name = df_name if name == "df" else name
    kwds = {"nobs": [20, 30], "effect_size": [0.3], df_name: 2, name: value}
    with pytest.raises(error, match=f"^{name} "):
        cls().plot_power(**kwds)
    # no empty figure is left
    assert plt.get_fignums() == []


def test_power_solver():
    # messing up the solver to trigger backup

    nip = smp.NormalIndPower()

    # check result
    es0 = 0.1
    pow_ = nip.solve_power(
        es0, nobs1=1600, alpha=0.01, power=None, ratio=1, alternative="larger"
    )
    # value is regression test
    assert_almost_equal(pow_, 0.69219411243824214, decimal=5)
    es = nip.solve_power(
        None, nobs1=1600, alpha=0.01, power=pow_, ratio=1, alternative="larger"
    )
    assert_almost_equal(es, es0, decimal=4)
    assert_equal(nip.cache_fit_res[0], 1)
    assert_equal(len(nip.cache_fit_res), 2)

    # cause first optimizer to fail
    nip.start_bqexp["effect_size"] = {"upp": -10, "low": -20}
    nip.start_ttp["effect_size"] = 0.14
    es = nip.solve_power(
        None, nobs1=1600, alpha=0.01, power=pow_, ratio=1, alternative="larger"
    )
    assert_almost_equal(es, es0, decimal=4)
    assert_equal(nip.cache_fit_res[0], 1)
    assert_equal(len(nip.cache_fit_res), 3, err_msg=repr(nip.cache_fit_res))

    nip.start_ttp["effect_size"] = np.nan
    es = nip.solve_power(
        None, nobs1=1600, alpha=0.01, power=pow_, ratio=1, alternative="larger"
    )
    assert_almost_equal(es, es0, decimal=4)
    assert_equal(nip.cache_fit_res[0], 1)
    assert_equal(len(nip.cache_fit_res), 4)

    # Test our edge-case where effect_size = 0
    es = nip.solve_power(nobs1=1600, alpha=0.01, effect_size=0, power=None)
    assert_almost_equal(es, 0.01)

    # I let this case fail, could be fixed for some statistical tests
    # (we should not get here in the first place)
    # effect size is negative, but last stage brentq uses [1e-8, 1-1e-8]
    with pytest.warns(ConvergenceWarning):
        es = nip.solve_power(
            None,
            nobs1=1600,
            alpha=0.01,
            power=0.005,
            ratio=1,
            alternative="larger",
        )
    assert np.isnan(es)

    with pytest.warns(HypothesisTestWarning):
        with pytest.raises(ValueError):
            nip.solve_power(
                nobs1=None,
                effect_size=0,
                alpha=0.01,
                power=0.005,
                ratio=1,
                alternative="larger",
            )


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
def test_solve_power_zero_effect_size_alpha(alternative):
    # with effect size 0 the power is alpha for any sample size, so the alpha
    # that gives a power is that power
    tt = smp.TTestPower()
    assert_allclose(tt.power(0, 10, 0.3, alternative=alternative), 0.3, rtol=1e-12)
    with pytest.warns(HypothesisTestWarning, match="Effect size of 0"):
        alpha = tt.solve_power(
            effect_size=0, nobs=10, alpha=None, power=0.3, alternative=alternative
        )
    assert_allclose(alpha, 0.3, rtol=1e-12)


@pytest.mark.parametrize(
    "kwds",
    [
        {"effect_size": None, "nobs": None, "alpha": 0.05, "power": 0.8},
        {"effect_size": 0.5, "nobs": 20, "alpha": 0.05, "power": 0.8},
    ],
)
def test_solve_power_needs_one_none(kwds):
    with pytest.raises(ValueError, match="need exactly one keyword that is None"):
        smp.TTestPower().solve_power(**kwds)


@pytest.mark.parametrize("alpha", [0.05, 0.01])
def test_solve_power_alpha_search_leaves_unit_interval(alpha):
    # The first root finder does not converge for these problems, and the
    # fallback fsolve evaluates the power at alpha < 0. The check of alpha then
    # raised, and the solve failed although the problem has a solution. The
    # solution is exact to 1e-13 with scipy 1.15, 1.18 and the development
    # version. (A problem like effect_size=0.1, nobs=1000, alpha=0.01 is only
    # solved to a relative error of 1e-4 with scipy 1.15.)
    es, nobs = 0.3, 300
    power = smp.TTestPower().power(es, nobs, alpha)
    solved = smp.TTestPower().solve_power(
        effect_size=es, nobs=nobs, alpha=None, power=power
    )
    assert_allclose(solved, alpha, rtol=1e-3)


def test_solve_power_no_solution_returns_nan():
    # GH#9378: when the power equation has no solution the root finder
    # cannot converge. Previously solve_power still returned the last value
    # the solver evaluated -- a bracket bound such as 10 -- which
    # masqueraded as a valid sample size. It should return nan instead,
    # while still warning that it failed to converge.
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    tt = smp.TTestPower()

    # 'smaller' alternative with a positive effect size and a target power
    # below alpha is not intercepted by the up-front sign check, but the
    # target exceeds the attainable maximum (about 0.018 at nobs=2), so
    # the root finder fails.
    with pytest.warns(
        ConvergenceWarning,
        match=r"last value evaluated by the root finder was \[?\d",
    ):
        val = tt.solve_power(
            effect_size=0.5,
            nobs=None,
            alpha=0.05,
            power=0.03,
            alternative="smaller",
        )
    assert np.isnan(val)
    assert_equal(tt.cache_fit_res[0], 0)

    # a solvable case is unaffected and still returns a finite sample size
    val = tt.solve_power(
        effect_size=0.5,
        nobs=None,
        alpha=0.05,
        power=0.8,
        alternative="larger",
    )
    assert np.isfinite(val)


def test_solve_power_impossible_one_sided_raises():
    # GH#9378: a one-sided alternative with an effect size of the opposite
    # sign keeps the attained power below alpha for any sample size, so
    # solving for a sample size with power >= alpha is impossible. Such
    # requests are intercepted up front with an informative error instead
    # of a ConvergenceWarning and nan from the root finder.
    tt = smp.TTestPower()
    ttind = smp.TTestIndPower()
    nip = smp.NormalIndPower()

    match = "No solution exists"
    with pytest.raises(ValueError, match=match):
        tt.solve_power(
            effect_size=0.5,
            nobs=None,
            alpha=0.05,
            power=0.8,
            alternative="smaller",
        )
    with pytest.raises(ValueError, match=match):
        tt.solve_power(
            effect_size=-0.5,
            nobs=None,
            alpha=0.05,
            power=0.8,
            alternative="larger",
        )
    with pytest.raises(ValueError, match=match):
        ttind.solve_power(
            effect_size=0.5,
            nobs1=None,
            alpha=0.05,
            power=0.8,
            ratio=1,
            alternative="smaller",
        )
    with pytest.raises(ValueError, match=match):
        nip.solve_power(
            effect_size=0.5,
            nobs1=None,
            alpha=0.05,
            power=0.8,
            ratio=1,
            alternative="smaller",
        )
    with pytest.raises(ValueError, match=match):
        ttind.solve_power(
            effect_size=0.5,
            nobs1=10,
            alpha=0.05,
            power=0.8,
            ratio=None,
            alternative="smaller",
        )

    # matching signs still solve
    res = tt.solve_power(
        effect_size=0.5,
        nobs=None,
        alpha=0.05,
        power=0.8,
        alternative="larger",
    )
    assert_almost_equal(res, 26.1375, decimal=3)
    res = tt.solve_power(
        effect_size=-0.5,
        nobs=None,
        alpha=0.05,
        power=0.8,
        alternative="smaller",
    )
    assert_almost_equal(res, 26.1375, decimal=3)

    # a wrong-signed effect size with target power below alpha can have a
    # valid solution and is not intercepted
    res = tt.solve_power(
        effect_size=0.5,
        nobs=None,
        alpha=0.05,
        power=0.01,
        alternative="smaller",
    )
    roundtrip = tt.power(effect_size=0.5, nobs=res, alpha=0.05, alternative="smaller")
    assert_almost_equal(roundtrip, 0.01, decimal=6)

    # solving for other parameters is not affected by the sign check
    res = tt.solve_power(
        effect_size=0.5,
        nobs=25,
        alpha=None,
        power=0.8,
        alternative="smaller",
    )
    assert np.isfinite(res)
    res = tt.solve_power(
        effect_size=None,
        nobs=25,
        alpha=0.05,
        power=0.8,
        alternative="smaller",
    )
    assert res < 0


_SOLVE_POWER_CASES = [
    (smp.TTestPower, "nobs"),
    (smp.TTestPower, "effect_size"),
    (smp.TTestPower, "alpha"),
    (smp.TTestPower, "power"),
    (smp.TTestIndPower, "nobs1"),
    (smp.TTestIndPower, "effect_size"),
    (smp.TTestIndPower, "alpha"),
    (smp.TTestIndPower, "power"),
    (smp.NormalIndPower, "nobs1"),
    (smp.NormalIndPower, "effect_size"),
    (smp.NormalIndPower, "alpha"),
    (smp.NormalIndPower, "power"),
]


def _solve_power_kwds(cls, solve_for):
    nobs_kw = "nobs" if cls is smp.TTestPower else "nobs1"
    kwds = {"effect_size": 0.5, nobs_kw: 30, "alpha": 0.05, "power": 0.8}
    kwds[solve_for] = None
    return kwds


@pytest.mark.parametrize("cls, solve_for", _SOLVE_POWER_CASES)
@pytest.mark.parametrize(
    "bad", ["one-sided", "one_sided", "bogus", "Larger", "Two-Sided"]
)
def test_solve_power_invalid_alternative_raises(cls, solve_for, bad):
    # GH#9378: an invalid ``alternative`` (e.g. the "one-sided" spelling
    # that appears in some documentation) should raise an informative
    # ``ValueError`` up front. Previously the ``string_like`` validation only
    # ran inside ``ttest_power`` during root finding, where the resulting
    # ``ValueError`` was swallowed and ``solve_power`` returned ``nan`` with a
    # confusing ``ConvergenceWarning`` when solving for the sample size.
    # The spellings are case sensitive, as in ``power`` and ``ttest_power``.
    kwds = _solve_power_kwds(cls, solve_for)
    with pytest.raises(ValueError, match="alternative must be one of"):
        cls().solve_power(alternative=bad, **kwds)


@pytest.mark.parametrize("cls, solve_for", _SOLVE_POWER_CASES)
def test_solve_power_alternative_deprecated_alias(cls, solve_for):
    # the deprecated "2s" alias still works in solve_power, with a single
    # FutureWarning, and gives the same result as "two-sided"
    kwds = _solve_power_kwds(cls, solve_for)
    expected = cls().solve_power(alternative="two-sided", **kwds)
    with pytest.warns(FutureWarning, match="is a deprecated alias") as record:
        res = cls().solve_power(alternative="2s", **kwds)
    assert len([r for r in record if issubclass(r.category, FutureWarning)]) == 1
    assert_allclose(res, expected, rtol=1e-12)


# TODO: can something useful be made from this?
def test_power_solver_warn():
    # messing up the solver to trigger warning
    # I wrote this with scipy 0.9,
    # convergence behavior of scipy 0.11 is different,
    # fails at a different case, but is successful where it failed before

    pow_ = 0.69219411243824214  # from previous function
    nip = smp.NormalIndPower()
    # using nobs, has one backup (fsolve)
    nip.start_bqexp["nobs1"] = {"upp": 50, "low": -20}
    # the solver evaluates the power at the negative lower bound of nobs
    with warns_or_none(RuntimeWarning, match="invalid value encountered in sqrt"):
        val = nip.solve_power(
            0.1, nobs1=None, alpha=0.01, power=pow_, ratio=1, alternative="larger"
        )

    assert_almost_equal(val, 1600, decimal=4)
    assert_equal(nip.cache_fit_res[0], 1)
    assert_equal(len(nip.cache_fit_res), 3)

    # case that has convergence failure, and should warn
    nip.start_ttp["nobs1"] = np.nan

    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    with (
        pytest.warns(ConvergenceWarning),
        warns_or_none(RuntimeWarning, match="invalid value encountered in sqrt"),
    ):
        nip.solve_power(
            0.1, nobs1=None, alpha=0.01, power=pow_, ratio=1, alternative="larger"
        )
    # this converges with scipy 0.11  ???
    # nip.solve_power(0.1, nobs1=None, alpha=0.01, power=pow_, ratio=1, alternative='larger')

    with (
        pytest.warns(ConvergenceWarning),
        warns_or_none(RuntimeWarning, match="invalid value encountered in sqrt"),
    ):
        nip.solve_power(
            0.1, nobs1=None, alpha=0.01, power=pow_, ratio=1, alternative="larger"
        )
    assert_equal(nip.cache_fit_res[0], 0)
    assert_equal(len(nip.cache_fit_res), 3)


def test_normal_sample_size_one_tail():
    # Test that using default value of std_alternative does not raise an
    # exception. A power of 0.8 and alpha of 0.05 were chosen to reflect
    # commonly used values in hypothesis testing. Difference in means and
    # standard deviation of null population were chosen somewhat arbitrarily --
    # there's nothing special about those values. Return value doesn't matter
    # for this "test", so long as an exception is not raised.
    smp.normal_sample_size_one_tail(5, 0.8, 0.05, 2, std_alternative=None)

    # Test that zero is returned in the correct elements if power is less
    # than alpha.
    alphas = np.asarray([0.01, 0.05, 0.1, 0.5, 0.8])
    powers = np.asarray([0.99, 0.95, 0.9, 0.5, 0.2])
    # zero_mask = np.where(alphas - powers > 0, 0.0, alphas - powers)
    nobs_with_zeros = smp.normal_sample_size_one_tail(5, powers, alphas, 2, 2)
    # check_nans = np.isnan(zero_mask) == np.isnan(nobs_with_nans)
    assert_array_equal(nobs_with_zeros[powers <= alphas], 0)


# (function, fixed arguments, argument, values)
_SEQUENCE_CASES = [
    (smp.ttest_power, {"nobs": 20, "alpha": 0.05}, "effect_size", [0.5, -0.3]),
    (smp.ttest_power, {"effect_size": 0.5, "alpha": 0.05}, "nobs", [20, 30]),
    (smp.ttest_power, {"effect_size": 0.5, "nobs": 20}, "alpha", [0.05, 0.1]),
    (smp.ttest_power, {"effect_size": 0.5, "nobs": 20, "alpha": 0.05}, "df",
     [10, 30]),
    (smp.normal_power, {"nobs": 20, "alpha": 0.05}, "effect_size", [0.5, -0.3]),
    (smp.normal_power, {"effect_size": 0.5, "nobs": 20}, "alpha", [0.05, 0.1]),
    (smp.normal_power, {"effect_size": 0.5, "nobs": 20, "alpha": 0.05}, "sigma",
     [1.0, 2.0]),
    (smp.normal_power_het, {"nobs": 20, "alpha": 0.05}, "diff", [0.5, -0.3]),
    (smp.normal_power_het, {"diff": 0.5, "nobs": 20}, "alpha", [0.05, 0.1]),
    (smp.normal_power_het, {"diff": 0.5, "nobs": 20, "alpha": 0.05}, "std_null",
     [1.0, 2.0]),
    (smp.normal_power_het, {"diff": 0.5, "nobs": 20, "alpha": 0.05},
     "std_alternative", [1.0, 2.0]),
    (smp.normal_sample_size_one_tail, {"diff": 0.5, "power": 0.8, "alpha": 0.05},
     "std_null", [1.0, 2.0]),
    (smp.normal_sample_size_one_tail, {"diff": 0.5, "power": 0.8, "alpha": 0.05},
     "std_alternative", [1.0, 2.0]),
    (smp.ftest_anova_power, {"nobs": 40, "alpha": 0.05}, "effect_size",
     [0.3, 0.5]),
    (smp.ftest_anova_power, {"effect_size": 0.3, "alpha": 0.05}, "nobs",
     [40, 60]),
    (smp.ftest_anova_power, {"effect_size": 0.3, "nobs": 40, "alpha": 0.05},
     "k_groups", [2, 3]),
    (smp.ftest_power, {"df2": 40, "df1": 3, "alpha": 0.05}, "effect_size",
     [0.3, 0.1]),
    (smp.ftest_power, {"effect_size": 0.3, "df1": 3, "alpha": 0.05}, "df2",
     [40, 50]),
    (smp.ftest_power, {"effect_size": 0.3, "df2": 40, "alpha": 0.05}, "df1",
     [3, 5]),
    (smp.ftest_power_f2, {"df_num": 3, "df_denom": 40, "alpha": 0.05},
     "effect_size", [0.3, 0.1]),
    (smp.ftest_power_f2, {"effect_size": 0.3, "df_num": 3, "alpha": 0.05},
     "df_denom", [40, 50]),
    (smp.ftest_power_f2, {"effect_size": 0.3, "df_denom": 40, "alpha": 0.05},
     "df_num", [3, 5]),
    (smp.TTestPower().power, {"effect_size": 0.5, "nobs": 20}, "alpha",
     [0.05, 0.1]),
    (smp.NormalIndPower().power, {"effect_size": 0.5, "nobs1": 20}, "alpha",
     [0.05, 0.1]),
]
_SEQUENCE_IDS = [
    f"{getattr(case[0], '__qualname__', case[0])}-{case[2]}" for case in _SEQUENCE_CASES
]


@pytest.mark.parametrize("convert", [list, tuple])
@pytest.mark.parametrize(
    "func, fixed, arg, values", _SEQUENCE_CASES, ids=_SEQUENCE_IDS
)
def test_power_sequence_arguments(func, fixed, arg, values, convert):
    # the power functions broadcast arrays, and lists and tuples are converted
    # to arrays. Python arithmetic with a list raised a TypeError, and
    # ftest_power_f2 repeated a list effect_size 44 times (list * int)
    expected = [func(**fixed, **{arg: value}) for value in values]
    res = func(**fixed, **{arg: convert(values)})
    assert np.shape(res) == (2,)
    assert_allclose(res, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "power_func",
    [
        lambda alternative: smp.ttest_power(0.5, 20, 0.05, alternative=alternative),
        lambda alternative: smp.normal_power(0.5, 20, 0.05, alternative=alternative),
        lambda alternative: smp.normal_power_het(
            0.5, 20, 0.05, alternative=alternative
        ),
    ],
    ids=["ttest_power", "normal_power", "normal_power_het"],
)
def test_alternative_deprecated_alias(power_func):
    # the undocumented "2s" short form still works but warns, and is
    # equivalent to spelling out "two-sided"
    with pytest.warns(FutureWarning, match="is a deprecated alias"):
        power_alias = power_func("2s")
    power_canonical = power_func("two-sided")
    assert power_alias == power_canonical

    with pytest.raises(ValueError, match="alternative must be one of"):
        power_func("bogus")


def _ttest_power_het_integral(diff, nobs, alpha, s0, s1, df, alternative):
    # Conditional on V=v, T1 > c iff
    # Z > (c*s0*sqrt(v/df) - diff*sqrt(nobs))/s1. Integrate this normal
    # probability against chi-square(df), without any noncentral-t routines.
    tail_alpha = alpha / 2 if alternative == "two-sided" else alpha
    lower = stats.t.ppf(tail_alpha, df)
    upper = stats.t.isf(tail_alpha, df)

    def integrand(v):
        scale = s0 * np.sqrt(v / df)
        shift = diff * np.sqrt(nobs)
        probability = 0.0
        if alternative != "smaller":
            probability += stats.norm.sf((upper * scale - shift) / s1)
        if alternative != "larger":
            probability += stats.norm.cdf((lower * scale - shift) / s1)
        return probability * stats.chi2.pdf(v, df)

    result, error = integrate.quad(integrand, 0, np.inf, epsabs=1e-11, epsrel=1e-11)
    assert error < 1e-10
    return result


@pytest.mark.parametrize("alternative", ["larger", "smaller", "two-sided"])
@pytest.mark.parametrize("scales", [(1.0, 2.0), (2.0, 1.0)])
@pytest.mark.parametrize(
    "diff,nobs,alpha,ddof",
    [(0.3, 10, 0.05, 1), (-0.2, 30, 0.1, 17.5), (0.0, 50, 0.01, 1), (0.4, 12, 0.05, 0)],
)
def test_ttest_power_het_integral(alternative, scales, diff, nobs, alpha, ddof):
    s0, s1 = scales
    df = nobs - ddof
    expected = _ttest_power_het_integral(diff, nobs, alpha, s0, s1, df, alternative)
    actual = smp.ttest_power_het(diff, nobs, alpha, s0, s1, alternative, ddof=ddof)
    # atol, the absolute error of the quadrature
    assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("alternative", ["larger", "smaller", "two-sided"])
@pytest.mark.parametrize("diff", [-0.3, 0.0, 0.3])
@pytest.mark.parametrize("ddof", [1, 17.5])
def test_ttest_power_het_equal_scales(alternative, diff, ddof):
    # exact for equal scales, the power of the t-test with df = nobs - ddof
    expected = smp.ttest_power(diff / 2, 30, 0.05, df=30 - ddof, alternative=alternative)
    for s1 in (None, 2.0):
        actual = smp.ttest_power_het(diff, 30, 0.05, 2, s1, alternative, ddof=ddof)
        assert_allclose(actual, expected, rtol=1e-13)


@pytest.mark.parametrize("alternative", ["larger", "smaller", "two-sided"])
@pytest.mark.parametrize("scales", [(1.0, 2.0), (2.0, 1.0)])
def test_ttest_power_het_normal_limit(alternative, scales):
    # with 1e7 degrees of freedom the power is that of the normal test
    s0, s1 = scales
    nobs = 1e7
    diff = np.array([-0.3, 0, 0.3]) * np.sqrt(30 / nobs)
    expected = smp.normal_power_het(diff, nobs, 0.05, s0, s1, alternative)
    actual = smp.ttest_power_het(diff, nobs, 0.05, s0, s1, alternative)
    # the correction of order 1 / df is relatively larger in the far tail,
    # where the power is 4e-7. SciPy before 1.15 computes that tail of the
    # noncentral t distribution to only about 3e-4 relative, 1e-10 absolute;
    # atol 1e-9 covers it and is far below any power of interest.
    assert_allclose(actual, expected, rtol=2e-5, atol=1e-9)


@pytest.mark.parametrize("alternative", ["larger", "smaller", "two-sided"])
def test_ttest_power_het_broadcast_and_scale(alternative):
    diff = np.array([[-0.2], [0.3]])
    nobs = np.array([10, 30, 50])
    alpha = np.array([0.01, 0.05, 0.1])
    s0, s1 = np.array([1, 2, 1]), np.array([2, 1, 1])
    actual = smp.ttest_power_het(diff, nobs, alpha, s0, s1, alternative)
    expected = np.array(
        [
            [
                _ttest_power_het_integral(d, n, a, x, y, n - 1, alternative)
                for n, a, x, y in zip(nobs, alpha, s0, s1, strict=True)
            ]
            for d in diff[:, 0]
        ]
    )
    # SciPy 1.14's CDFLIB nctdtr differs from quadrature by up to 8e-10
    # in the small one-sided probabilities here, including on CPython.
    assert_allclose(actual, expected, rtol=1e-8, atol=1e-9)
    # lists and pandas objects give the same result
    res = smp.ttest_power_het(
        diff.tolist(), pd.Series(nobs), list(alpha), s0, pd.Series(s1), alternative
    )
    assert isinstance(res, np.ndarray)
    assert_allclose(res, actual, rtol=1e-14)
    scaled = smp.ttest_power_het(7 * diff, nobs, alpha, 7 * s0, 7 * s1, alternative)
    assert_allclose(actual, scaled, rtol=1e-12)


def test_ttest_power_het_symmetry():
    diff = np.array([0.1, 0.3, 0.5])
    for s0, s1 in [(1, 2), (2, 1)]:
        upper = smp.ttest_power_het(diff, 20, 0.05, s0, s1, "larger")
        lower = smp.ttest_power_het(-diff, 20, 0.05, s0, s1, "smaller")
        assert_allclose(upper, lower, rtol=1e-6, atol=1e-10)
        positive = smp.ttest_power_het(diff, 20, 0.05, s0, s1)
        negative = smp.ttest_power_het(-diff, 20, 0.05, s0, s1)
        assert_allclose(positive, negative, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize(
    "n1, n2, sd1, sd2, diff, power_sim",
    results_ttest_power_het.pooled_ttest_power,
)
def test_ttest_power_het_pooled_two_sample(n1, n2, sd1, sd2, diff, power_sim):
    # The pooled two-sample t-test with unequal group variances, the power is
    # an approximation. The relative errors of the simulated power are below
    # 0.5%, those of the approximation up to 1.3%. A normal test statistic
    # with the critical value of the t distribution is off by up to 7%.
    nobs = n1 + n2
    std_alternative = np.sqrt(nobs * (sd1**2 / n1 + sd2**2 / n2))
    var_pooled = ((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / (nobs - 2)
    std_null = np.sqrt(nobs * var_pooled * (1 / n1 + 1 / n2))
    power = smp.ttest_power_het(diff, nobs, 0.05, std_null, std_alternative, ddof=2)
    assert_allclose(power, power_sim, rtol=0.02)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("name", ["nobs", "std_null", "std_alternative"])
@pytest.mark.parametrize("value", [0, -1, -np.inf, np.inf, np.nan])
@pytest.mark.parametrize("alternative", ["larger", "smaller", "two-sided"])
def test_ttest_power_het_invalid_values_nan(name, value, alternative):
    # the power is nan elementwise for invalid values, as in ttest_power
    kwds = dict(diff=0.3, nobs=20, alpha=0.05, std_null=1.0, std_alternative=2.0)
    expected = smp.ttest_power_het(**kwds, alternative=alternative)
    kwds[name] = [kwds[name], value]
    actual = smp.ttest_power_het(**kwds, alternative=alternative)
    assert np.isfinite(actual[0])
    assert_allclose(actual[0], expected, rtol=1e-14)
    assert np.isnan(actual[1])


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_ttest_power_het_df_not_positive_nan():
    # df = nobs - ddof must be positive
    power = smp.ttest_power_het(0.3, [20, 2, 1.5, 1], 0.05, 1, 2, ddof=1.5)
    assert np.all(np.isfinite(power[:2]))
    assert np.all(np.isnan(power[2:]))
    power = smp.ttest_power_het(0.3, [0.5, 0], 0.05, 1, 2, ddof=0)
    assert np.isfinite(power[0])
    assert np.isnan(power[1])
    # nan in diff propagates
    power = smp.ttest_power_het([0.3, np.nan], 20, 0.05, 1, 2)
    assert np.isfinite(power[0])
    assert np.isnan(power[1])
    # scalar arguments give a scalar
    assert isinstance(smp.ttest_power_het(0.3, 20, 0.05, 1, 2), float)


def test_ttest_power_het_invalid_alpha_ddof_alternative():
    for alpha in (0, 1, -0.1, 1.1, np.nan, [0.05, 1.0]):
        with pytest.raises(ValueError, match="alpha must be in the range"):
            smp.ttest_power_het(0.3, 20, alpha)
    for ddof in (-1, -1e-8, np.inf, np.nan):
        with pytest.raises(ValueError, match="ddof must be non-negative and finite"):
            smp.ttest_power_het(0.3, 20, 0.05, ddof=ddof)
    for ddof in ("1", [1, 2]):
        with pytest.raises(TypeError, match="ddof must be float_like"):
            smp.ttest_power_het(0.3, 20, 0.05, ddof=ddof)
    with pytest.raises(ValueError, match="alternative must be one of"):
        smp.ttest_power_het(0.3, 20, 0.05, alternative="bogus")


@pytest.mark.parametrize("power", [0.5, 0.8, 0.95])
@pytest.mark.parametrize("effect_size", [0.2, 0.5, 1.2])
def test_ttest_sample_size_one_tail_equal_scales(power, effect_size):
    # equal scales, the sample size of the one-sided t-test
    expected = smp.TTestPower().solve_power(
        effect_size=effect_size, alpha=0.05, power=power, alternative="larger"
    )
    nobs = smp.ttest_sample_size_one_tail(2 * effect_size, power, 0.05, 2)
    assert_allclose(nobs, expected, rtol=1e-6)
    nobs = smp.ttest_sample_size_one_tail(-2 * effect_size, power, 0.05, 2, 2)
    assert_allclose(nobs, expected, rtol=1e-6)
    # the t-test needs more observations than the normal test
    assert nobs > smp.normal_sample_size_one_tail(effect_size, power, 0.05)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("ddof", [0, 1, 2, 3.5])
def test_ttest_sample_size_one_tail_roundtrip(ddof):
    diff = np.array([[0.3], [-0.6], [2.0]])
    power = np.array([0.5, 0.8, 0.9, 0.95])
    std_null = np.array([1.0, 1.0, 2.0, 0.5])
    std_alternative = np.array([1.0, 2.0, 1.0, 1.5])
    nobs = smp.ttest_sample_size_one_tail(
        diff, power, 0.05, std_null, std_alternative, ddof=ddof
    )
    assert nobs.shape == (3, 4)
    assert np.all(nobs > ddof + 1)
    for alternative, sign in [("larger", 1), ("smaller", -1)]:
        mask = np.broadcast_to(sign * diff > 0, nobs.shape)
        power_nobs = smp.ttest_power_het(
            diff, nobs, 0.05, std_null, std_alternative, alternative, ddof=ddof
        )
        assert_allclose(power_nobs[mask], np.broadcast_to(power, nobs.shape)[mask])
    # lists give the same result, a scalar a scalar
    res = smp.ttest_sample_size_one_tail(
        diff.tolist(), list(power), 0.05, list(std_null), list(std_alternative), ddof=ddof
    )
    assert_allclose(res, nobs, rtol=1e-14)
    res = smp.ttest_sample_size_one_tail(0.3, 0.8, 0.05, 1.0, 2.0, ddof=ddof)
    assert isinstance(res, float)
    assert_allclose(res, nobs[0, 1], rtol=1e-14)


# R stats::pt and uniroot, see results/generate_results_ttest_power_het.R.
# The columns are diff, nobs, alpha, std_null, std_alternative, ddof and the
# power for the alternatives larger, smaller and two-sided
@pytest.mark.parametrize(
    "args, ddof, expected",
    [
        (
            (0.3, 40, 0.05, 1, 1.5),
            1,
            (0.558707502896228, 0.00908207119423687, 0.4755038760222),
        ),
        (
            (0.5, 25, 0.1, 2, 1),
            2,
            (0.459462985628209, 8.25235502599497e-07, 0.213309623342325),
        ),
        (
            (-0.4, 60, 0.01, 1, 1.2),
            1,
            (3.50540824667345e-06, 0.721738405416345, 0.642754347229252),
        ),
    ],
)
def test_ttest_power_het_r(args, ddof, expected):
    power = [
        smp.ttest_power_het(*args, alternative=alternative, ddof=ddof)
        for alternative in ("larger", "smaller", "two-sided")
    ]
    # atol, the absolute error of the noncentral t distribution in R
    atol = 1e-6 if PYTHON_IMPL_WASM or SP_LT_115 else 1e-11
    assert_allclose(power, expected, rtol=1e-10, atol=atol)


@pytest.mark.parametrize(
    "args, ddof, expected",
    [
        # equal scales, also power.t.test
        ((0.5, 0.8, 0.05, 1, 1), 1, 26.1375038059686),
        ((0.3, 0.9, 0.025, 2, 2), 1, 468.921524198829),
        ((0.5, 0.8, 0.05, 1, 1.5), 1, 34.875498339529),
        ((0.4, 0.9, 0.05, 2, 1), 2, 133.10875600751),
        ((0.8, 0.5, 0.01, 1, 2), 2, 11.5193770200976),
    ],
)
def test_ttest_sample_size_one_tail_r(args, ddof, expected):
    nobs = smp.ttest_sample_size_one_tail(*args, ddof=ddof)
    assert_allclose(nobs, expected, rtol=1e-6 if PYTHON_IMPL_WASM or SP_LT_115 else 1e-9)


def test_ttest_sample_size_one_tail_small_df():
    # The power for one degree of freedom, nobs = ddof + 1, is 0.4126 for
    # diff = 2 and ddof = 2. It is at least the target power for all sample
    # sizes, and the sample size is ddof + 1.
    for power in [0.1, 0.4]:
        nobs = smp.ttest_sample_size_one_tail(2.0, power, 0.05, ddof=2)
        assert_allclose(nobs, 3, rtol=1e-15)
    # The sample size of the normal test is below ddof + 1, that of the
    # t-test above it
    nobs_normal = smp.normal_sample_size_one_tail(2.0, 0.5, 0.05)
    nobs = smp.ttest_sample_size_one_tail(2.0, 0.5, 0.05, ddof=2)
    assert nobs_normal < 3 < nobs
    assert_allclose(smp.ttest_power_het(2.0, nobs, 0.05, ddof=2, alternative="larger"), 0.5)
    # If std_null is larger than std_alternative, then the power first
    # decreases with the sample size. It is 0.0407 at nobs = 2 and has a
    # minimum of 0.0202 at about nobs = 7.4. The sample size is the root on
    # the increasing part of the power curve, here below the sample size of
    # the normal test.
    target = 0.0305
    nobs = smp.ttest_sample_size_one_tail(0.3, target, 0.05, 2, 1)
    assert 7.4 < nobs < smp.normal_sample_size_one_tail(0.3, target, 0.05, 2, 1)
    power = smp.ttest_power_het(0.3, nobs * np.array([1, 1.1, 2]), 0.05, 2, 1, "larger")
    assert_allclose(power[0], target)
    assert np.all(np.diff(power) > 0)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "name, value",
    [
        ("diff", 0),
        ("diff", np.nan),
        ("diff", np.inf),
        ("std_null", 0),
        ("std_null", -1),
        ("std_null", np.inf),
        ("std_null", np.nan),
        ("std_alternative", 0),
        ("std_alternative", -1),
        ("std_alternative", np.inf),
        ("std_alternative", np.nan),
    ],
)
def test_ttest_sample_size_one_tail_invalid_values_nan(name, value):
    kwds = dict(diff=0.5, power=0.8, alpha=0.05, std_null=1.0, std_alternative=2.0)
    expected = smp.ttest_sample_size_one_tail(**kwds)
    kwds[name] = [kwds[name], value]
    nobs = smp.ttest_sample_size_one_tail(**kwds)
    assert_allclose(nobs[0], expected, rtol=1e-14)
    assert np.isnan(nobs[1])


def test_ttest_sample_size_one_tail_raises():
    for value in (0, 1, -0.1, np.nan, [0.8, 1.0]):
        with pytest.raises(ValueError, match="power must be in the range"):
            smp.ttest_sample_size_one_tail(0.5, value, 0.05)
        with pytest.raises(ValueError, match="alpha must be in the range"):
            smp.ttest_sample_size_one_tail(0.5, 0.8, value)
    for ddof in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="ddof must be non-negative and finite"):
            smp.ttest_sample_size_one_tail(0.5, 0.8, 0.05, ddof=ddof)
    # also if there is no sample size to compute
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smp.ttest_sample_size_one_tail(0, 0.8, 1.5)
    with pytest.raises(ValueError, match="ddof must be non-negative and finite"):
        smp.ttest_sample_size_one_tail(0, 0.8, 0.05, ddof=-1)


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
@pytest.mark.parametrize("nobs", [5, 20, 50.5, 200])
def test_ttest_ind_power_ratio_zero_is_one_sample(alternative, nobs):
    # ratio=0 is the convention for a one-sample t-test with nobs1
    # observations; it used to raise a ZeroDivisionError for Python scalars and
    # to return alpha with a RuntimeWarning for numpy scalars
    ind = smp.TTestIndPower()
    one = smp.TTestPower()
    effect_size = -0.5 if alternative == "smaller" else 0.5
    p_zero = ind.power(effect_size, nobs, 0.05, ratio=0, alternative=alternative)
    p_one = one.power(effect_size, nobs, 0.05, alternative=alternative)
    assert_allclose(p_zero, p_one, rtol=1e-12)
    assert np.ndim(p_zero) == 0
    # df is honored, and defaults to nobs1 - 1
    p_df = ind.power(
        effect_size, nobs, 0.05, ratio=0, df=nobs - 1, alternative=alternative
    )
    assert_allclose(p_df, p_zero, rtol=1e-12)
    p_df = ind.power(effect_size, nobs, 0.05, ratio=0, df=7, alternative=alternative)
    expected = smp.ttest_power(effect_size, nobs, 0.05, df=7, alternative=alternative)
    assert_allclose(p_df, expected, rtol=1e-12)
    assert not np.isclose(p_df, p_zero, rtol=1e-6)


@pytest.mark.parametrize(
    "effect_size, nobs1, alpha, alternative, power_r",
    [
        (0.5, 50, 0.05, "two-sided", 0.933897581262),
        (0.2, 5, 0.05, "two-sided", 0.0642695740480347),
        (0.2, 5, 0.01, "two-sided", 0.0135358237849607),
        (0.5, 20, 0.05, "larger", 0.6951493382),
        (0.5, 50.5, 0.05, "two-sided", 0.9361781095),
    ],
)
def test_ttest_ind_power_ratio_zero_r(effect_size, nobs1, alpha, alternative, power_r):
    # R 4.6.1, package pwr 1.3-0:
    # pwr.t.test(n = nobs1, d = effect_size, sig.level = alpha,
    #            type = "one.sample", alternative = c("two.sided", "greater"))$power
    # R has no equivalent of ratio=0 in the two-sample functions
    res = smp.TTestIndPower().power(
        effect_size, nobs1, alpha, ratio=0, alternative=alternative
    )
    # the noncentral t distribution of SciPy on WASM is accurate to about 1e-8
    assert_allclose(res, power_r, rtol=1e-7)


def test_ttest_ind_power_ratio_zero_is_not_the_limit():
    # ratio=0 is a convention: for ratio -> 0 the second sample vanishes and
    # the power goes to alpha, it does not go to the one-sample power
    ind = smp.TTestIndPower()
    assert_allclose(ind.power(0.5, 50, 0.05, ratio=1e-9), 0.05, atol=1e-6)
    assert ind.power(0.5, 50, 0.05, ratio=0) > 0.9


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
def test_ttest_ind_solve_power_ratio_zero(alternative):
    ind = smp.TTestIndPower()
    one = smp.TTestPower()
    sign = -1 if alternative == "smaller" else 1
    kwds = {"ratio": 0, "alternative": alternative}

    nobs1 = ind.solve_power(sign * 0.5, None, 0.05, 0.8, **kwds)
    nobs = one.solve_power(sign * 0.5, None, 0.05, 0.8, alternative=alternative)
    assert_allclose(nobs1, nobs, rtol=1e-5)
    assert_allclose(ind.power(sign * 0.5, nobs1, 0.05, **kwds), 0.8, rtol=1e-5)

    effect_size = ind.solve_power(None, 30, 0.05, 0.8, **kwds)
    expected = one.solve_power(None, 30, 0.05, 0.8, alternative=alternative)
    assert_allclose(effect_size, expected, rtol=1e-5)
    assert_allclose(ind.power(effect_size, 30, 0.05, **kwds), 0.8, rtol=1e-5)

    alpha = ind.solve_power(sign * 0.5, 30, None, 0.8, **kwds)
    expected = one.solve_power(sign * 0.5, 30, None, 0.8, alternative=alternative)
    assert_allclose(alpha, expected, rtol=1e-5)
    assert_allclose(ind.power(sign * 0.5, 30, alpha, **kwds), 0.8, rtol=1e-5)

    # solving for the power does not depend on the root finding
    power = ind.solve_power(sign * 0.5, 30, 0.05, None, **kwds)
    assert_allclose(power, ind.power(sign * 0.5, 30, 0.05, **kwds), rtol=1e-12)


# R 4.6.1, package pwr 1.3-0, effect size 0.5, nobs1 = 50, alpha = 0.05; the
# first element is for ratio = 0, the others for ratio = 0.5 and 1:
# pwr.t.test(n = 50, d = 0.5, sig.level = 0.05, type = "one.sample",
#            alternative = alt)$power
# pwr.t2n.test(n1 = 50, n2 = c(25, 50), d = 0.5, sig.level = 0.05,
#              alternative = alt)$power
# with alt in c("two.sided", "greater", "less")
POWER_RATIO_R = {
    "two-sided": [0.933897581262, 0.521721300128, 0.696893405534],
    "larger": [0.967206745826, 0.647066651831, 0.798936164150],
    "smaller": [1.42685133153e-07, 1.22510474520e-04, 1.83145096917e-05],
}
RATIOS = np.array([0.0, 0.5, 1.0])


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
def test_ttest_ind_power_ratio_array(alternative):
    ind = smp.TTestIndPower()
    kwds = {"alternative": alternative}
    res = ind.power(0.5, 50, 0.05, ratio=RATIOS, **kwds)
    assert isinstance(res, np.ndarray)
    assert res.shape == (3,)
    # the noncentral t distribution of SciPy on WASM is accurate to about 1e-8
    # (absolute), which matters for the tiny powers of the other alternative
    assert_allclose(res, POWER_RATIO_R[alternative], rtol=1e-6, atol=1e-8)
    # same as the scalar calls
    expected = [ind.power(0.5, 50, 0.05, ratio=r, **kwds) for r in RATIOS]
    assert_allclose(res, expected, rtol=1e-12)
    # a list works too, and df is applied to all elements
    assert_allclose(ind.power(0.5, 50, 0.05, ratio=list(RATIOS), **kwds), res)
    res_df = ind.power(0.5, 50, 0.05, ratio=RATIOS, df=30, **kwds)
    expected = [ind.power(0.5, 50, 0.05, ratio=r, df=30, **kwds) for r in RATIOS]
    assert_allclose(res_df, expected, rtol=1e-12)


def test_ttest_ind_power_ratio_array_positive():
    # array ratio without zero works as before the ratio=0 support
    ind = smp.TTestIndPower()
    ratios = np.array([0.5, 1.0, 2.0])
    res = ind.power(0.5, 50, 0.05, ratio=ratios)
    # R 4.6.1, pwr 1.3-0: pwr.t2n.test(n1 = 50, n2 = c(25, 50, 100), d = 0.5)
    # the noncentral t distribution of SciPy on WASM is accurate to about 1e-8
    assert_allclose(res, [0.521721300128, 0.696893405534, 0.818063361118], rtol=1e-7)
    assert_array_equal(res, [ind.power(0.5, 50, 0.05, ratio=r) for r in ratios])


def test_ttest_ind_power_ratio_broadcast():
    ind = smp.TTestIndPower()
    ratios = np.array([0.0, 1.0, 2.0])
    effect_size = np.array([[0.2], [0.5]])
    res = ind.power(effect_size, 50, 0.05, ratio=ratios)
    assert res.shape == (2, 3)
    for i, es in enumerate([0.2, 0.5]):
        expected = [ind.power(es, 50, 0.05, ratio=r) for r in ratios]
        assert_allclose(res[i], expected, rtol=1e-12)

    nobs1 = np.array([20, 50, 100])
    res = ind.power(0.5, nobs1, 0.05, ratio=ratios)
    assert res.shape == (3,)
    expected = [
        ind.power(0.5, n, 0.05, ratio=r) for n, r in zip(nobs1, ratios, strict=True)
    ]
    assert_allclose(res, expected, rtol=1e-12)


def test_ttest_ind_power_ratio_series():
    ind = smp.TTestIndPower()
    ratios = pd.Series(RATIOS, index=list("abc"))
    res = ind.power(0.5, 50, 0.05, ratio=ratios)
    assert_allclose(res, POWER_RATIO_R["two-sided"], rtol=1e-6)


def test_ttest_ind_power_ratio_series_result():
    ind = smp.TTestIndPower()
    ratios = pd.Series(RATIOS, index=list("abc"))
    # without a zero the Series input keeps working as before, with a Series
    # as result
    res = ind.power(0.5, 50, 0.05, ratio=ratios.iloc[1:])
    assert isinstance(res, pd.Series)
    assert_allclose(res.to_numpy(), POWER_RATIO_R["two-sided"][1:], rtol=1e-6)
    assert list(res.index) == ["b", "c"]


@pytest.mark.parametrize(
    "func, kwds, arg",
    [
        (smp.ttest_power, {"effect_size": 0.3, "nobs": 40, "alpha": 0.05}, "nobs"),
        (smp.ttest_power, {"effect_size": 0.3, "nobs": 40, "alpha": 0.05}, "df"),
        (
            smp.ftest_anova_power,
            {"effect_size": 0.3, "nobs": 40, "alpha": 0.05, "k_groups": 3},
            "k_groups",
        ),
        (
            smp.ftest_power,
            {"effect_size": 0.3, "df2": 40, "df1": 3, "alpha": 0.05},
            "df1",
        ),
        (
            smp.ftest_power_f2,
            {"effect_size": 0.1, "df_num": 3, "df_denom": 40, "alpha": 0.05},
            "df_denom",
        ),
        (
            smp.normal_sample_size_one_tail,
            {"diff": 0.3, "power": 0.8, "alpha": 0.05, "std_null": 1.0},
            "std_alternative",
        ),
        (
            smp.TTestIndPower().power,
            {"effect_size": 0.3, "nobs1": 40, "alpha": 0.05},
            "nobs1",
        ),
    ],
)
def test_power_pandas_argument_keeps_index(func, kwds, arg):
    # integer pandas input is converted to double and keeps its type, so that
    # the result has its index
    values = pd.Series([30, 40, 50], index=list("abc"), dtype=np.int8)
    res = func(**{**kwds, arg: values})
    expected = [func(**{**kwds, arg: float(value)}) for value in values]
    assert isinstance(res, pd.Series)
    assert list(res.index) == ["a", "b", "c"]
    assert_allclose(res.to_numpy(), expected, rtol=1e-12)


@pytest.mark.parametrize("bad", [-1, -1e-10, np.nan, [0.5, -1.0], [1.0, np.nan]])
def test_ttest_ind_ratio_invalid(bad):
    ind = smp.TTestIndPower()
    with pytest.raises(ValueError, match="ratio must be non-negative"):
        ind.power(0.5, 50, 0.05, ratio=bad)
    with pytest.raises(ValueError, match="ratio must be non-negative"):
        ind.power(0.5, 50, 0.05, ratio=np.asarray(bad))
    # solve_power validates before the root finding, which would swallow the
    # error and return nan with a ConvergenceWarning
    for args in [
        (0.5, None, 0.05, 0.8),
        (None, 50, 0.05, 0.8),
        (0.5, 50, None, 0.8),
        (0.5, 50, 0.05, None),
    ]:
        with pytest.raises(ValueError, match="ratio must be non-negative"):
            ind.solve_power(*args, ratio=bad)


@pytest.mark.parametrize("bad", [-1, -1e-10, -40, np.nan])
def test_normal_ind_ratio_invalid(bad):
    # a negative or NaN ratio used to give the power of the one sample test,
    # which is the documented result of ratio=0 only
    nip = smp.NormalIndPower()
    # R 4.6.2, pwr 1.3-0, pwr.norm.test(d = 0.5, n = 20)$power
    assert_allclose(nip.power(0.5, 20, 0.05, ratio=0), 0.608779484645457, rtol=1e-12)
    with pytest.raises(ValueError, match="ratio must be non-negative"):
        nip.power(0.5, 20, 0.05, ratio=bad)
    for args in [
        (0.5, None, 0.05, 0.8),
        (None, 50, 0.05, 0.8),
        (0.5, 50, None, 0.8),
        (0.5, 50, 0.05, None),
    ]:
        with pytest.raises(ValueError, match="ratio must be non-negative"):
            nip.solve_power(*args, ratio=bad)


# R 4.6.2, pwr 1.3-0, effect size 0.3, nobs1 = 50, alpha = 0.05, two-sided;
# the first element is ratio = 0, the others ratio = 0.5, 1 and 2:
# pwr.norm.test(d = 0.3, n = 50)$power
# pwr.2p2n.test(h = 0.3, n1 = 50, n2 = c(25, 50, 100))$power
NORMAL_IND_POWER_R = [
    0.564116025431004,
    0.231827528807684,
    0.323041159776805,
    0.409968111537594,
]


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_normal_ind_power_ratio_array():
    # an array ratio raised "The truth value of an array ... is ambiguous";
    # ratio=0 is the one sample test elementwise, as in TTestIndPower, without
    # a warning for the division by nobs2 = 0 that is not used
    nip = smp.NormalIndPower()
    ratios = np.array([0, 0.5, 1, 2])
    res = nip.power(0.3, 50, 0.05, ratio=ratios)
    assert isinstance(res, np.ndarray)
    assert_allclose(res, NORMAL_IND_POWER_R, rtol=1e-12)
    assert_allclose(nip.power(0.3, 50, 0.05, ratio=list(ratios)), res, rtol=1e-15)
    res_series = nip.power(0.3, 50, 0.05, ratio=pd.Series(ratios))
    assert_allclose(res_series, res, rtol=1e-15)
    # broadcasting with nobs1, one-sided alternatives and ddof as the scalar
    # calls
    nobs1 = np.array([[20], [50]])
    for ddof in [0, 3]:
        nip = smp.NormalIndPower(ddof=ddof)
        for alternative in ["two-sided", "larger", "smaller"]:
            res = nip.power(0.3, nobs1, 0.05, ratio=ratios, alternative=alternative)
            assert res.shape == (2, 4)
            for i, j in np.ndindex(*res.shape):
                expected = nip.power(
                    0.3, nobs1[i, 0], 0.05, ratio=ratios[j], alternative=alternative
                )
                assert_allclose(res[i, j], expected, rtol=1e-13)
    # negative or NaN elements raise
    for bad in [[0.5, -1.0], np.array([1.0, np.nan])]:
        with pytest.raises(ValueError, match="ratio must be non-negative"):
            nip.power(0.3, 50, 0.05, ratio=bad)


# R 4.6.2, uniroot(tol=1e-12) of the power of the two-sided z-test with the
# effective sample size 1 / (1 / (n1 - ddof) + 1 / (n1 * ratio - ddof)), and
# n1 - ddof for the one sample test, ratio=0
@pytest.mark.parametrize(
    "ddof, ratio, nobs1",
    [
        (3, 0.25, 446.277162066),
        (3, 0.1, 986.912014097),
        (1, 0.01, 8907.19627372),
        (3, 0, 90.209561215),
    ],
)
def test_normal_ind_solve_power_nobs1_ddof(ddof, ratio, nobs1):
    # the second sample has no more than ddof observations at the start of the
    # search, and nan was returned
    nip = smp.NormalIndPower(ddof=ddof)
    res = nip.solve_power(
        effect_size=0.3, nobs1=None, alpha=0.05, power=0.8, ratio=ratio
    )
    assert_allclose(res, nobs1, rtol=1e-6)


@pytest.mark.parametrize(
    "ddof, nobs1, power, ratio",
    [
        (3, 200, 0.6, 0.391037339788),
        (1, 200, 0.6, 0.379600065984),
        (3, 400, 0.8, 0.286900132054),
    ],
)
def test_normal_ind_solve_power_ratio_ddof(ddof, nobs1, power, ratio):
    nip = smp.NormalIndPower(ddof=ddof)
    res = nip.solve_power(
        effect_size=0.3, nobs1=nobs1, alpha=0.05, power=power, ratio=None
    )
    # the search stops at the default xtol of 1e-5 of brentq_expanding
    assert_allclose(res, ratio, rtol=1e-4)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_power_effect_size_aliases(close_figures):
    # "es" and "effect size" are documented aliases of "effect_size"
    nobs = np.array([10, 50])
    effect_size = np.linspace(0.1, 1, 10)
    for dep_var in ["effect_size", "es", "effect size"]:
        fig = smp.TTestIndPower().plot_power(
            dep_var=dep_var, nobs=nobs, effect_size=effect_size
        )
        ax = fig.axes[0]
        assert ax.get_xlabel() == "Effect Size"
        assert len(ax.lines) == 2
        for line, n in zip(ax.lines, nobs, strict=True):
            assert_allclose(line.get_xdata(), effect_size, rtol=1e-15)
            expected = smp.TTestIndPower().power(effect_size, n, 0.05)
            assert_allclose(line.get_ydata(), expected, rtol=1e-15)
    with pytest.raises(ValueError, match="depvar not implemented"):
        smp.TTestIndPower().plot_power(dep_var="effect-size", nobs=nobs)


@pytest.mark.parametrize(
    "cls, kwargs",
    [
        (smp.TTestPower, {"effect_size": 0.3, "nobs": 50}),
        (smp.NormalIndPower, {"effect_size": 0.3, "nobs1": 50}),
        (smp.FTestPower, {"effect_size": 0.3, "df_num": 3, "df_denom": 57}),
        (smp.FTestPowerF2, {"effect_size": 0.3, "df_num": 3, "df_denom": 57}),
    ],
)
def test_power_class_invalid_inputs_raises(cls, kwargs):
    # alpha outside (0, 1) previously returned power > 1 or nan silently
    with pytest.raises(ValueError, match="alpha must be in the range"):
        cls().power(alpha=2, **kwargs)
    if cls in (smp.FTestPower, smp.FTestPowerF2):
        with pytest.raises(ValueError, match="df_num and df_denom must be positive"):
            cls().power(effect_size=0.3, df_num=-1, df_denom=57, alpha=0.05)
        with pytest.raises(ValueError, match="df_num and df_denom must be positive"):
            cls().power(effect_size=0.3, df_num=3, df_denom=0, alpha=0.05)
    p = cls().power(alpha=0.05, **kwargs)
    assert np.isfinite(p)
    assert 0 < p < 1


POWER_ALPHA = [
    (smp.TTestPower().power, {"effect_size": 0.3, "nobs": 50}),
    (smp.TTestIndPower().power, {"effect_size": 0.3, "nobs1": 50}),
    (smp.NormalIndPower().power, {"effect_size": 0.3, "nobs1": 50}),
    (smp.FTestPower().power, {"effect_size": 0.3, "df_num": 3, "df_denom": 57}),
    (smp.FTestPowerF2().power, {"effect_size": 0.3, "df_num": 3, "df_denom": 57}),
    (smp.FTestAnovaPower().power, {"effect_size": 0.3, "nobs": 60, "k_groups": 3}),
    (smp.ttest_power, {"effect_size": 0.3, "nobs": 50}),
    (smp.normal_power, {"effect_size": 0.3, "nobs": 50}),
    (smp.normal_power_het, {"diff": 0.3, "nobs": 50}),
    (smp.ftest_power, {"effect_size": 0.3, "df2": 57, "df1": 3}),
    (smp.ftest_power_f2, {"effect_size": 0.3, "df_num": 3, "df_denom": 57}),
    (smp.ftest_anova_power, {"effect_size": 0.3, "nobs": 60}),
]
POWER_ALPHA_IDS = [
    "TTestPower",
    "TTestIndPower",
    "NormalIndPower",
    "FTestPower",
    "FTestPowerF2",
    "FTestAnovaPower",
    "ttest_power",
    "normal_power",
    "normal_power_het",
    "ftest_power",
    "ftest_power_f2",
    "ftest_anova_power",
]


@pytest.mark.parametrize("func, kwargs", POWER_ALPHA, ids=POWER_ALPHA_IDS)
def test_power_alpha_range(func, kwargs):
    # alpha outside (0, 1) was only checked by four of the classes: 0 and 1
    # gave a power of 0 and 1, alpha above 1 a power above 1 and a negative
    # alpha nan
    bad = [0, 1, True, 1.5, -0.1, np.nan, [0.05, 1.5], [0.05, 0]]
    for alpha in [*bad, [np.nan, np.nan], [np.nan, 5], [True, False]]:
        with pytest.raises(ValueError, match="alpha must be in the range"):
            func(alpha=alpha, **kwargs)
    power = func(alpha=np.array([0.01, 0.05, 0.1]), **kwargs)
    assert power.shape == (3,)
    assert np.all(np.diff(power) > 0)
    assert_allclose(power[1], func(alpha=0.05, **kwargs), rtol=1e-12)


@pytest.mark.parametrize(
    "cls, kwargs",
    [
        (smp.TTestPower, {"effect_size": 0.5, "nobs": 30, "power": 0.8}),
        (smp.TTestIndPower, {"effect_size": 0.5, "nobs1": 30, "power": 0.8}),
        (smp.NormalIndPower, {"effect_size": 0.5, "nobs1": 30, "power": 0.8}),
        (
            smp.FTestPower,
            {"effect_size": 0.3, "df_num": 3, "df_denom": 57, "power": 0.5},
        ),
        (
            smp.FTestPowerF2,
            {"effect_size": 0.1, "df_num": 3, "df_denom": 57, "power": 0.5},
        ),
        (smp.FTestAnovaPower, {"effect_size": 0.25, "nobs": 60, "power": 0.8}),
    ],
)
def test_solve_power_for_alpha(cls, kwargs):
    # solving for alpha evaluates the power function while searching, and
    # the check of alpha must not stand in the way
    alpha = cls().solve_power(alpha=None, **kwargs)
    assert 0 < alpha < 1
    kwds = dict(kwargs)
    power = kwds.pop("power")
    assert_allclose(cls().power(alpha=alpha, **kwds), power, rtol=1e-5)


def test_ttest_power_far_tail_not_nan():
    # special.nctdtr can return nan far in the tails (scipy gh-25470);
    # the power of an ordinary test must not become nan
    pow_ = smp.TTestPower().power(0.3, 1000, 0.05)
    assert np.isfinite(pow_)
    assert_allclose(pow_, 1, atol=1e-10)
    # R 4.6.1, pwr 1.3-0, pwr.t.test(n=1237, d=0.5, type="two.sample")$power
    pow_ = smp.TTestIndPower().power(0.5, 1237, 0.05)
    assert_allclose(pow_, 1, atol=1e-10)


# Power of the one sample t-test with effect size 0.5 (-0.5 for "smaller") and
# alpha 0.05, for nobs = 10 and df = 9 (first element) and df = 5 (second),
# R 4.6.2:
# pwr.t.test(n = 10, d = 0.5, sig.level = 0.05, type = "one.sample",
#            alternative = alt)$power  # pwr 1.3-0
# 1 - pt(qt(0.975, 5), 5, ncp = 0.5 * sqrt(10)) +
#     pt(qt(0.025, 5), 5, ncp = 0.5 * sqrt(10))  # two-sided, df = 5
# 1 - pt(qt(0.95, 5), 5, ncp = 0.5 * sqrt(10))  # larger, df = 5
# pt(qt(0.05, 5), 5, ncp = -0.5 * sqrt(10))  # smaller, df = 5
TTEST_POWER_R = {
    "two-sided": [0.293175606514385, 0.251758561047317],
    "larger": [0.427289826771351, 0.390604209610848],
    "smaller": [0.427289826771351, 0.390604209610848],
}


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
def test_ttest_power_df_not_positive_elementwise(alternative):
    # A df <= 0 makes the power nan for those elements only; the whole result
    # used to be a scalar nan
    effect_size = -0.5 if alternative == "smaller" else 0.5
    expected = TTEST_POWER_R[alternative]
    kwds = {"alternative": alternative}
    df = np.array([-1.0, 9, 0, 5])
    res = smp.ttest_power(effect_size, 10, 0.05, df=df, **kwds)
    assert res.shape == (4,)
    assert np.all(np.isnan(res[[0, 2]]))
    assert_allclose(res[[1, 3]], expected, rtol=POWER_RTOL)
    # the default df = nobs - 1, also through TTestPower; a negative nobs
    # (searched by the root finding of solve_power) gives nan without warning
    nobs = np.array([1, 10, 0.5, -2])
    for res in [
        smp.ttest_power(effect_size, nobs, 0.05, **kwds),
        smp.TTestPower().power(effect_size, nobs, 0.05, **kwds),
    ]:
        assert res.shape == (4,)
        assert np.all(np.isnan(res[[0, 2, 3]]))
        assert_allclose(res[1], expected[0], rtol=POWER_RTOL)
    # a Series keeps its index
    nobs = pd.Series([10.0, 1.0], index=["a", "b"])
    res = smp.ttest_power(effect_size, nobs, 0.05, **kwds)
    assert isinstance(res, pd.Series)
    assert list(res.index) == ["a", "b"]
    assert_allclose(res["a"], expected[0], rtol=POWER_RTOL)
    assert np.isnan(res["b"])
    # a scalar df <= 0 gives nan as before
    assert np.isnan(smp.ttest_power(effect_size, 10, 0.05, df=0, **kwds))


def test_ttest_power_small_alpha_not_nan():
    # both the cdf and its reflection were nan in the lower tail for alpha from
    # about 1e-12 to 1e-5 in this example (previously 536 of 2998 alphas)
    alpha = np.logspace(-12, -0.001, 2998)
    power = np.array([smp.TTestPower().power(1.0, 50, a) for a in alpha])
    assert np.all(np.isfinite(power))
    assert np.all(np.diff(power) > -1e-12)
    # R 4.6.1, pwr 1.3-0
    # pwr.t.test(n=50, d=1, sig.level=alpha, type="one.sample")$power
    alpha = [1e-12, 1e-10, 1e-8, 1e-6, 1e-5]
    expected = [
        0.0405096719210527,
        0.204604203411695,
        0.573291656181119,
        0.905732544135957,
        0.973852570784929,
    ]
    power = [smp.TTestPower().power(1.0, 50, a) for a in alpha]
    assert_allclose(power, expected, rtol=POWER_RTOL)


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
@pytest.mark.parametrize("nobs, df", [(1, None), (10, 0), (10, -1)])
def test_ttest_power_no_degrees_of_freedom_nan(alternative, nobs, df):
    # the t distribution needs df > 0, so there is no power for nobs=1 (the
    # default df is nobs - 1 = 0) or a non-positive df
    power = smp.ttest_power(0.5, nobs, 0.05, df=df, alternative=alternative)
    assert np.isnan(power)


@pytest.mark.parametrize("nobs1", [685, 1237, 1833])
def test_solve_effect_size_smaller(nobs1):
    # by symmetry the 'smaller' solution is minus the 'larger' solution
    p = smp.TTestIndPower()
    kwds = {"nobs1": nobs1, "alpha": 0.05, "power": 0.8}
    es_larger = p.solve_power(alternative="larger", **kwds)
    es_smaller = p.solve_power(alternative="smaller", **kwds)
    assert_allclose(es_smaller, -es_larger, rtol=1e-5)


class _NanPower(smp.TTestIndPower):
    """Power function that is nan for effect sizes above ``nan_above``"""

    nan_above = 0.4

    def power(
        self, effect_size, nobs1, alpha, ratio=1, df=None, alternative="two-sided"
    ):
        if effect_size > self.nan_above:
            return np.nan
        return super().power(
            effect_size, nobs1, alpha, ratio=ratio, df=df, alternative=alternative
        )


def test_solve_power_rejects_jump_as_root():
    # a power function that is nan on part of the bracket must not produce
    # a "converged" root at the nan boundary
    kwds = {"nobs1": 1237, "alpha": 0.05, "power": 0.8, "alternative": "smaller"}
    with pytest.warns(ConvergenceWarning):
        es = _NanPower().solve_power(**kwds)
    assert np.isnan(es)


def test_solve_power_nan_region_with_root():
    # same as above, but the nan region leaves the root of the equation
    # R 4.6.1, pwr 1.3-0, solution for 'larger'
    # pwr.t.test(n=1237, power=0.8, sig.level=0.05, d=NULL, type="two.sample",
    #            alternative="greater")$d = 0.100007522036773
    class NanPowerFar(_NanPower):
        nan_above = 2.0

    kwds = {"nobs1": 1237, "alpha": 0.05, "power": 0.8, "alternative": "smaller"}
    es = NanPowerFar().solve_power(**kwds)
    assert_allclose(es, -0.100007522036773, atol=1e-5)


@pytest.mark.parametrize(
    "effect_size, nobs, expected",
    [
        (1.0, 50, 1.55870183959859e-07),
        (0.5, 200, 3.23943954424975e-09),
    ],
)
def test_solve_power_alpha_small_root(effect_size, nobs, expected):
    # the roots are far below the default x tolerance of brentq
    # R 4.6.1, pwr 1.3-0, uniroot (tol=1e-14) on log(sig.level) of
    # pwr.t.test(n=nobs, d=effect_size, sig.level=exp(log_alpha),
    #            type="one.sample")$power - 0.8
    alpha = smp.TTestPower().solve_power(
        effect_size=effect_size, nobs=nobs, power=0.8, alpha=None
    )
    assert_allclose(alpha, expected, rtol=1e-3)


def test_solve_power_alpha_no_root_nan():
    # The power of the 'smaller' test for a positive effect size stays below
    # 0.5 in the whole search range of alpha, so there is no solution.
    # R 4.6.1, pwr 1.3-0, pwr.t.test(n=1500, d=0.2, sig.level=0.999999,
    #                                type="one.sample", alternative="less")
    # has power 0.0015
    with pytest.warns(ConvergenceWarning):
        alpha = smp.TTestPower().solve_power(
            effect_size=0.2, nobs=1500, power=0.5, alpha=None, alternative="smaller"
        )
    assert np.isnan(alpha)


def test_solve_power_evaluation_limit():
    # A power function that never reaches the target power makes the bracket
    # search expand forever if its iteration limit is raised. solve_power
    # stops after 500 evaluations of the power function.
    class ConstantPower(smp.TTestPower):
        def power(self, effect_size, nobs, alpha, df=None, alternative="two-sided"):
            return 0.1

    pw = ConstantPower()
    pw.start_bqexp["nobs"] = {
        "low": 2.0, "start_upp": 50.0, "increasing": True, "max_it": 1000
    }
    with pytest.raises(RuntimeError, match="possible endless loop"):
        pw.solve_power(effect_size=0.5, nobs=None, alpha=0.05, power=0.8)


@pytest.mark.parametrize(
    "x, expected",
    [
        (-1.96, 1.391293061255217e-30),
        (1.96, 2.737100334771259e-14),
        ([-1.96, 1.96], [1.391293061255217e-30, 2.737100334771259e-14]),
    ],
)
def test_nct_cdf_tail_fallback_scalar_and_array(x, expected):
    # Fixed references from conditional-normal / chi-squared integration
    # (60 and 85 decimal digits) avoid platform-dependent SciPy NaNs.
    # The absolute tolerance covers cancellation in the reflected tail.
    assert_allclose(smp.nct_cdf(x, 999, 0.3 * np.sqrt(1000)), expected, atol=1e-12)


def test_nct_cdf_sf_far_tail_limit():
    # CDFLIB returns nan for the cdf and for its reflection here. The exact
    # probabilities (mpmath integration over the chi-squared density at 50
    # digits) are 8.6e-35 and 2.3e-38; R's pt() is only accurate to about
    # 1e-13 in this tail, pt(-9.52, 49, ncp=sqrt(50)) = 6.7e-14.
    nc = np.sqrt(50)
    assert_allclose(smp.nct_cdf(-7.75, 49, nc), 0, atol=1e-12)
    assert_allclose(smp.nct_cdf(-9.52, 49, nc), 0, atol=1e-12)
    assert_allclose(smp.nct_cdf(9.52, 49, -nc), 1, atol=1e-12)
    assert_allclose(smp.nct_sf(9.52, 49, -nc), 0, atol=1e-12)
    assert_allclose(smp.nct_sf(-9.52, 49, nc), 1, atol=1e-12)
    # an array with nan and finite entries, the finite entries are unchanged;
    # exact cdf(5; 49, sqrt(50)) = 0.030847613410683136
    res = smp.nct_cdf(np.array([-9.52, 5.0]), 49, nc)
    assert_allclose(res, [0, 0.030847613410683136], rtol=NCT_RTOL, atol=1e-12)
    # invalid arguments stay nan
    assert np.isnan(smp.nct_cdf(np.nan, 49, nc))
    assert np.isnan(smp.nct_cdf(-9.52, -1, nc))


def test_nct_cdf_sf_keep_pandas_type():
    nc = np.sqrt(50)
    x = pd.Series([-9.52, 5.0], index=["a", "b"])
    for func in (smp.nct_cdf, smp.nct_sf):
        # with and without nan from CDFLIB in the input
        for xs in (x, x.iloc[1:]):
            res = func(xs, 49, nc)
            assert isinstance(res, pd.Series)
            assert_array_equal(res.index, xs.index)
    assert_allclose(
        smp.nct_cdf(x, 49, nc), [0, 0.030847613410683136], rtol=NCT_RTOL, atol=1e-12
    )


def test_nct_sf_upper_tail_relative_accuracy():
    # exact value from mpmath (50 digits) as the integral over the
    # chi-squared density of Phi(nc - x * sqrt(v / df)); 1 - cdf loses all but
    # about 6 digits here
    nc = 0.2 * np.sqrt(30)
    atol = 1e-10 if PYTHON_IMPL_WASM or SP_LT_115 else 0
    assert_allclose(
        smp.nct_sf(12.0, 29, nc), 7.6017385833974256e-11, rtol=1e-10, atol=atol
    )


@pytest.mark.parametrize("convert", [list, np.asarray, pd.Series])
def test_ncf_functions(convert):
    # R 4.6.2: pf(c(1.5, 0.5), 3, 10, ncp = 1), lower.tail = FALSE for the sf,
    # and qf(c(0.5, 0.9), 3, 10, ncp = 1). CDFLIB in scipy 1.18 agrees to about
    # 1e-10, in scipy 1.12 and older the cdf only to about 1e-6 and the ppf
    # to about 2e-5.
    x = convert([1.5, 0.5])
    cdf = smp.ncf_cdf(x, 3, 10, 1)
    assert_allclose(cdf, [0.610722210842621, 0.219461610224718], rtol=2e-6)
    sf = smp.ncf_sf(x, 3, 10, 1)
    assert_allclose(sf, [0.389277789157379, 0.780538389775282], rtol=2e-6)
    ppf = smp.ncf_ppf(convert([0.5, 0.9]), 3, 10, 1)
    assert_allclose(ppf, [1.14539749047734, 3.609375905636], rtol=5e-5)
    expected_type = pd.Series if convert is pd.Series else np.ndarray
    for res in (cdf, sf, ppf):
        assert isinstance(res, expected_type)


@pytest.mark.parametrize(
    "x, dfd, nc, expected",
    [
        # 60-digit reference values, gh-11491
        (100.0, 100, 10.0, 1.3841058819707835982e-28),
        (50.0, 100, 10.0, 5.7333495955282770086e-18),
        (100.0, 20, 3.0, 5.8592762402050951572e-12),
        # small positive nc, which is not the central F distribution
        (30.0, 20, 0.5, 2.58857548467828861e-8),
        (60.0, 100, 0.5, 2.00108488503259645e-27),
        # 1 - cdf returned 0.0 here, #11684
        (453.51790614753963, 30, 2.0, 9.9999999999976344154e-26),
    ],
)
def test_ncf_sf_upper_tail(x, dfd, nc, expected):
    assert_allclose(smp.ncf_sf(x, 5, dfd, nc), expected, rtol=1e-10, atol=0)


def test_ncf_sf_central_and_series():
    # nc == 0 is the central F distribution
    assert_allclose(smp.ncf_sf(2.0, 5, 20, 0.0), 0.12250724468184261, rtol=1e-12)
    nc = pd.Series([0.0, 10.0], index=["a", "b"])
    res = smp.ncf_sf(100.0, 5, 100, nc)
    assert isinstance(res, pd.Series)
    # 60-digit reference values, the central F survival function and nc=10
    expected = [2.6128192243443702e-37, 1.3841058819707835982e-28]
    assert_allclose(res, expected, rtol=1e-10, atol=0)
    assert_allclose(
        smp.ftest_anova_power(0.0, 106, 0.05, 6), 0.05, rtol=1e-10
    )


@pytest.mark.parametrize("nc", [[0.0, 10.0], (0.0, 10.0)])
def test_ncf_sf_nc_sequence(nc):
    # the comparison nc == 0 needs an array, not a list or a tuple
    expected = [2.6128192243443702e-37, 1.3841058819707835982e-28]
    assert_allclose(smp.ncf_sf(100.0, 5, 100, nc), expected, rtol=1e-10, atol=0)


@pytest.mark.parametrize(
    "q, dfn, dfd, nc, expected",
    [
        # 70-digit reference values (mpmath: the survival function as a
        # Poisson mixture of regularized incomplete beta functions, solved
        # for 1 - q with q the double). ncfdtri is off by 8e-8 at
        # q = 1 - 1e-10 and by 5e-2 at the largest double below 1, and
        # returns 1e100 from q = 1 - 1e-10 on in SciPy 1.14, #11684
        (0.9, 5, 30, 2.0, 2.8283966091941907598),
        (0.999, 5, 30, 2.0, 7.3854046619558199417),
        (0.9999999999, 5, 30, 2.0, 38.111694075465117663),
        (0.99999999999999, 5, 30, 2.0, 77.294241900963418072),
        (0.9999999999999999, 5, 30, 2.0, 107.14182777038221047),
        (0.99, 3, 10, 1.0, 8.5398848069344506384),
        (0.999999999999, 2, 20, 30.0, 788.93498698186309137),
        (0.999999999999, 10, 100, 10.0, 17.971237006607493527),
        (0.75, 4, 12, 0.5, 1.744919109195778581),
    ],
)
def test_ncf_ppf_upper_tail(q, dfn, dfd, nc, expected):
    res = smp.ncf_ppf(q, dfn, dfd, nc)
    assert isinstance(res, float)
    assert_allclose(res, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("convert", [list, np.asarray, pd.Series])
def test_ncf_ppf_both_tails(convert):
    # q <= 0.5 goes through ncfdtri, which is only accurate to about 1e-5 in
    # SciPy 1.14, and q > 0.5 through the survival function
    res = smp.ncf_ppf(convert([0.05, 0.5, 0.9, 0.9999999999]), 5, 30, 2.0)
    assert isinstance(res, pd.Series if convert is pd.Series else np.ndarray)
    res = np.asarray(res)
    assert_allclose(res[:2], [0.32629368715073358927, 1.2646483431750017652], rtol=5e-5)
    assert_allclose(res[2:], [2.8283966091941907598, 38.111694075465117663], rtol=1e-12)


def test_ncf_ppf_broadcast_and_dataframe():
    # the rows of q hold both tails, the columns are two noncentralities
    q = np.array([[0.1], [0.9]])
    res = smp.ncf_ppf(q, 5, 30, np.array([2.0, 10.0]))
    expected = [
        [0.45949204371324430432, 1.2914425142992417459],
        [2.8283966091941907598, 5.5571190403257998788],
    ]
    assert_allclose(res[0], expected[0], rtol=5e-5)
    assert_allclose(res[1], expected[1], rtol=1e-12)
    frame = pd.DataFrame({"a": [0.05, 0.9], "b": [0.5, 0.9999999999]}, index=["x", "y"])
    res = smp.ncf_ppf(frame, 5, 30, 2.0)
    assert isinstance(res, pd.DataFrame)
    assert_array_equal(res.index, frame.index)
    assert_array_equal(res.columns, frame.columns)
    assert_allclose(res.loc["y"], [2.8283966091941907598, 38.111694075465117663], rtol=1e-12)


def test_ncf_ppf_boundaries():
    # q = 1 is inf, also in SciPy 1.14, where ncfdtri returns nan
    res = smp.ncf_ppf([0.0, 1.0, 1.5, -0.1, np.nan], 5, 30, 2.0)
    assert_array_equal(res, [0.0, np.inf, np.nan, np.nan, np.nan])


@pytest.mark.parametrize(
    "power_class, solution",
    [
        (smp.TTestIndPower, 1.00851157425621),
        (smp.NormalIndPower, 0.960236190535714),
    ],
)
def test_solve_power_ratio_no_solution(power_class, solution):
    # with nobs1=20 the power is below 0.8 for any ratio, the bracket search
    # for ratio started at the int 2 and multiplied it by 10 until it
    # overflowed int64, and TTestIndPower raised a TypeError from scipy
    # instead of returning nan with a ConvergenceWarning
    pw = power_class()
    assert pw.power(0.5, 20, 0.05, ratio=1e8) < 0.8
    with pytest.warns(ConvergenceWarning):
        res = pw.solve_power(0.5, 20, 0.05, 0.8, ratio=None)
    assert np.isnan(res)

    # a ratio that has a solution is still found. The solutions are from
    # R 4.6.1 and pwr 1.3.0 (uniroot with tol=1e-13), n2 / n1 with n1 = 40:
    # pwr.t2n.test(n1 = 40, n2 = n2, d = 0.5, sig.level = 0.05)$power = 0.6
    # for the t test, and for the normal approximation
    # pwr.norm.test(d = 0.5, n = n, sig.level = 0.05)$power = 0.6 with
    # n = n1 * r / (1 + r) for the effective sample size, solved for r
    res = pw.solve_power(0.5, 40, 0.05, 0.6, ratio=None)
    assert_allclose(res, solution, rtol=1e-6)
    assert_allclose(pw.power(0.5, 40, 0.05, ratio=res), 0.6, rtol=1e-6)


# Labelled inputs. The functions whose pandas inputs were aligned partly by
# label and partly by position match them by label whatever the option
# future.match_labels says (fixed sites); the others pair them by position
# with a LabelMatchingWarning where matching by label changes the result, and
# match them by label with the option on (warning sites). The expected values
# are those of the inputs put in order by hand.
LAB = ["d", "b", "a", "c"]
PERM = [2, 0, 3, 1]
OPTION = "future.match_labels"
ES = [0.2, 0.5, 0.3, 0.8]
NOBS = [50.0, 200.0, 30.0, 80.0]
ALPHA = [0.05, 0.1, 0.01, 0.2]
STD_NULL = [1.0, 1.2, 0.9, 1.5]
STD_ALT = [1.1, 0.9, 1.3, 2.0]
POWERS = [0.8, 0.9, 0.7, 0.6]
DF1 = [1.0, 2.0, 3.0, 4.0]
DF = [40.0, 150.0, 25.0, 70.0]
NCC = [1.0, 0.0, 1.0, 2.0]
GROUPS = [2.0, 3.0, 4.0, 5.0]
STD_KW = {
    "diff": ES,
    "nobs": NOBS,
    "alpha": ALPHA,
    "std_null": STD_NULL,
    "std_alternative": STD_ALT,
}
SAMPLE_KW = {
    "diff": ES,
    "power": POWERS,
    "alpha": ALPHA,
    "std_null": STD_NULL,
    "std_alternative": STD_ALT,
}

FIXED_SITES = {
    "ttest_power": (
        smp.ttest_power,
        {"effect_size": ES, "nobs": NOBS, "alpha": ALPHA, "df": DF},
    ),
    "ftest_anova_power": (
        smp.ftest_anova_power,
        {"effect_size": ES, "nobs": NOBS, "alpha": ALPHA, "k_groups": GROUPS},
    ),
    "ftest_power": (
        smp.ftest_power,
        {"effect_size": ES, "df2": NOBS, "df1": DF1, "alpha": ALPHA, "ncc": NCC},
    ),
    "ftest_power_f2": (
        smp.ftest_power_f2,
        {
            "effect_size": ES,
            "df_num": DF1,
            "df_denom": NOBS,
            "alpha": ALPHA,
            "ncc": NCC,
        },
    ),
    "normal_sample_size_one_tail": (smp.normal_sample_size_one_tail, SAMPLE_KW),
    "TTestPower.power": (
        smp.TTestPower().power,
        {"effect_size": ES, "nobs": NOBS, "alpha": ALPHA, "df": DF},
    ),
    "TTestIndPower.power": (
        smp.TTestIndPower().power,
        {"effect_size": ES, "nobs1": NOBS, "alpha": ALPHA, "ratio": [1.0, 2, 0.5, 3]},
    ),
    "TTestIndPower.power ratio=0": (
        smp.TTestIndPower().power,
        {
            "effect_size": ES,
            "nobs1": NOBS,
            "alpha": ALPHA,
            "ratio": [1.0, 2, 0, 3],
            "df": DF,
        },
    ),
    "FTestPower.power": (
        smp.FTestPower().power,
        {
            "effect_size": ES,
            "df_num": NOBS,
            "df_denom": DF1,
            "alpha": ALPHA,
            "ncc": NCC,
        },
    ),
    "FTestPowerF2.power": (
        smp.FTestPowerF2().power,
        {
            "effect_size": ES,
            "df_num": DF1,
            "df_denom": NOBS,
            "alpha": ALPHA,
            "ncc": NCC,
        },
    ),
    "FTestAnovaPower.power": (
        smp.FTestAnovaPower().power,
        {"effect_size": ES, "nobs": NOBS, "alpha": ALPHA, "k_groups": GROUPS},
    ),
}
WARNING_SITES = {
    "normal_power": (
        smp.normal_power,
        {"effect_size": ES, "nobs": NOBS, "alpha": ALPHA, "sigma": STD_NULL},
    ),
    "normal_power_het": (smp.normal_power_het, STD_KW),
    "ttest_power_het": (smp.ttest_power_het, STD_KW),
    "ttest_sample_size_one_tail": (smp.ttest_sample_size_one_tail, SAMPLE_KW),
    "NormalIndPower.power": (
        smp.NormalIndPower().power,
        {"effect_size": ES, "nobs1": NOBS, "alpha": ALPHA, "ratio": [1.0, 2, 0, 3]},
    ),
    "GofChisquarePower.power": (
        smp.GofChisquarePower().power,
        {"effect_size": ES, "nobs": NOBS, "alpha": ALPHA, "n_bins": GROUPS},
    ),
}
FIXED_ARGUMENTS = [
    (site, name) for site in FIXED_SITES for name in FIXED_SITES[site][1]
]


def _series(values, index=LAB):
    return pd.Series(np.asarray(values, dtype=float), index=index)


def _labelled(values, index=LAB):
    return {name: _series(v, index) for name, v in values.items()}


def _arrays(values):
    return {name: np.asarray(v, dtype=float) for name, v in values.items()}


def _second(values):
    # the input that is changed: the second, a sample size or degrees of freedom
    return list(values)[1]


def _assert_same(result, expected):
    if isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(result, expected, rtol=1e-13)
    else:
        assert type(result) is type(expected)
        assert_allclose(result, expected, rtol=1e-13)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("site, name", FIXED_ARGUMENTS)
def test_labels_fixed_reordered(site, name, option):
    func, values = FIXED_SITES[site]
    reordered = _labelled(values)
    reordered[name] = reordered[name].iloc[::-1]
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = func(**_labelled(values))
        result = func(**reordered)
    assert_allclose(np.asarray(expected), func(**_arrays(values)), rtol=1e-13)
    # The inputs used to be aligned partly by label and partly by position.
    # The result has the order of the first input.
    order = [LAB.index(label) for label in reordered[next(iter(values))].index]
    _assert_same(result, expected.iloc[order])


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_different(site, option):
    func, values = FIXED_SITES[site]
    name = _second(values)
    inputs = _labelled(values)
    inputs[name] = _series(values[name], ["w", "x", "y", "z"])
    func_name = site.split(" ")[0]
    msg = f"{func_name}: {name}.index and {next(iter(values))}.index have different"
    with option_context(OPTION, option), pytest.raises(ValueError, match=msg):
        func(**inputs)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_default_index(site, option):
    # A default index is paired by position and has the labels of the others;
    # it used to raise a broadcast error
    func, values = FIXED_SITES[site]
    name = _second(values)
    inputs = _labelled(values)
    inputs[name] = _series(values[name], pd.RangeIndex(4))
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = func(**_labelled(values))
        result = func(**inputs)
    _assert_same(result, expected)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_shuffled_default_index(site, option):
    # 0, ..., n - 1 in another order next to a default index are the same
    # labels; the result has the order of the first input that is not a
    # default index
    func, values = FIXED_SITES[site]
    name = _second(values)
    inputs = _labelled(values, pd.RangeIndex(4))
    inputs[name] = inputs[name].iloc[PERM]
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = func(**_labelled(values, pd.RangeIndex(4)))
        result = func(**inputs)
    _assert_same(result, expected.iloc[PERM])


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_single_value(site, option):
    # A single labelled value broadcasts like a scalar, whatever its label
    func, values = FIXED_SITES[site]
    name = _second(values)
    inputs = _labelled(values)
    scalar = dict(inputs, **{name: values[name][0]})
    inputs[name] = _series(values[name][:1], ["q"])
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = func(**scalar)
        result = func(**inputs)
    _assert_same(result, expected)


@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_default_index_length(site):
    # Default indexes of different lengths are paired by position and raise;
    # pandas used to align them with nan for the missing labels
    func, values = FIXED_SITES[site]
    name = _second(values)
    inputs = _labelled(values, pd.RangeIndex(4))
    inputs[name] = inputs[name].iloc[:3]
    with pytest.raises(ValueError):
        func(**inputs)


@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_unchanged(site):
    # Arrays and identical labels are paired by position as before, without a
    # warning, also with the option on
    func, values = FIXED_SITES[site]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        arrays = func(**_arrays(values))
        labelled = func(**_labelled(values))
        with option_context(OPTION, True):
            arrays_on = func(**_arrays(values))
            labelled_on = func(**_labelled(values))
    assert isinstance(arrays, np.ndarray)
    _assert_same(arrays_on, arrays)
    expected = pd.Series(arrays, index=LAB)
    _assert_same(labelled_on, expected)
    _assert_same(labelled, expected)


@pytest.mark.parametrize("option", [False, True])
def test_labels_fixed_output_type(option):
    # The type of the result changes only with the option on
    alpha = pd.Series([0.05, 0.1], index=["a", "b"])
    with option_context(OPTION, option):
        res = smp.ttest_power(0.3, 50.0, alpha)
    expected = smp.ttest_power(0.3, 50.0, alpha.to_numpy())
    if option:
        _assert_same(res, pd.Series(expected, index=["a", "b"]))
    else:
        _assert_same(res, expected)


def test_labels_fixed_dataframe():
    # The rows and the columns of DataFrames are matched
    index, columns = ["a", "b", "c"], ["u", "v"]
    effect_size = pd.DataFrame([[0.2, 0.5], [0.3, 0.8], [0.4, 0.6]], index, columns)
    nobs = pd.DataFrame([[50.0, 200.0], [30.0, 80.0], [60.0, 90.0]], index, columns)
    expected = smp.ttest_power(effect_size, nobs, 0.05)
    assert_allclose(
        expected, smp.ttest_power(effect_size.to_numpy(), nobs.to_numpy(), 0.05)
    )
    res = smp.ttest_power(effect_size, nobs.iloc[[2, 0, 1], [1, 0]], 0.05)
    pd.testing.assert_frame_equal(res, expected, rtol=1e-13)
    with pytest.raises(ValueError, match=r"nobs\.columns and effect_size\.columns"):
        smp.ttest_power(effect_size, nobs.set_axis(["u", "w"], axis=1), 0.05)


def test_labels_fixed_values():
    # The example of the documentation: by label, not half aligned
    es = pd.Series([0.2, 0.5], index=["a", "b"])
    nobs1 = pd.Series([200.0, 50.0], index=["b", "a"])
    res = smp.TTestIndPower().power(es, nobs1, 0.05)
    expected = smp.TTestIndPower().power(np.array([0.2, 0.5]), [50.0, 200.0], 0.05)
    pd.testing.assert_series_equal(res, pd.Series(expected, index=["a", "b"]))
    # nobs1 = 50 and 200 per group, with the power of the pooled t-test
    # from the noncentral t distribution
    df = 2 * np.array([50.0, 200.0]) - 2
    nc = np.array([0.2, 0.5]) * np.sqrt(np.array([50.0, 200.0]) / 2)
    crit = stats.t.isf(0.025, df)
    power = stats.nct.sf(crit, df, nc) + stats.nct.cdf(-crit, df, nc)
    assert_allclose(res, power, rtol=1e-6)


def _frame_and_series(site, values):
    # The first input as a DataFrame with the columns u and v, the second as a
    # Series with the labels of the columns, and the others as scalars
    first, second = list(values)[:2]
    inputs = {name: v[0] for name, v in values.items()}
    if site.endswith("ratio=0"):
        inputs["ratio"] = 0.0
    frame = np.c_[values[first], values[first][::-1]]
    inputs[first] = pd.DataFrame(frame, index=LAB, columns=["u", "v"])
    inputs[second] = _series(values[second][:2], ["u", "v"])
    return inputs, first, second


def _to_numpy(inputs):
    return {
        name: x.to_numpy() if isinstance(x, (pd.Series, pd.DataFrame)) else x
        for name, x in inputs.items()
    }


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_series_columns(site, option):
    # A Series next to a DataFrame is paired with the columns, as NumPy pairs
    # a 1-d array with the last axis, and the result is a DataFrame with the
    # labels of the DataFrame. Depending on the argument, pandas used to raise
    # (a ufunc of a DataFrame and a Series) or to align them.
    func, values = FIXED_SITES[site]
    inputs, first, second = _frame_and_series(site, values)
    expected = func(**_to_numpy(inputs))
    expected = pd.DataFrame(expected, index=LAB, columns=["u", "v"])
    reordered = dict(inputs, **{second: inputs[second].iloc[::-1]})
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error")
        result = func(**inputs)
        result_reordered = func(**reordered)
    pd.testing.assert_frame_equal(result, expected, rtol=1e-13)
    pd.testing.assert_frame_equal(result_reordered, expected, rtol=1e-13)
    other = dict(inputs, **{second: inputs[second].set_axis(["u", "w"])})
    func_name = site.split(" ")[0]
    msg = f"{func_name}: {second}.index and {first}.columns have different"
    with option_context(OPTION, option), pytest.raises(ValueError, match=msg):
        func(**other)


def _check_warning(record, func_name, text):
    assert len(record) == 1
    message = str(record[0].message)
    assert message.startswith(f"{func_name} pairs labelled inputs by position")
    assert text in message
    # the warning points at the call in this file
    assert record[0].filename == __file__


@pytest.mark.parametrize("site", list(WARNING_SITES))
def test_labels_warn_reordered(site):
    func, values = WARNING_SITES[site]
    name = _second(values)
    reordered = _labelled(values)
    reordered[name] = reordered[name].iloc[::-1]
    by_position = _arrays(values)
    by_position[name] = by_position[name][::-1]
    with pytest.warns(LabelMatchingWarning) as record:
        result = func(**reordered)
    func_name = site.split(" ")[0]
    _check_warning(record, func_name, f"{name}.index has the labels of")
    _assert_same(result, func(**by_position))
    with option_context(OPTION, True), warnings.catch_warnings():
        warnings.simplefilter("error")
        result = func(**reordered)
    _assert_same(result, pd.Series(func(**_arrays(values)), index=LAB))


@pytest.mark.parametrize("site", list(WARNING_SITES))
def test_labels_warn_different(site):
    func, values = WARNING_SITES[site]
    name = _second(values)
    inputs = _labelled(values)
    inputs[name] = _series(values[name], ["w", "x", "y", "z"])
    with pytest.warns(LabelMatchingWarning) as record:
        result = func(**inputs)
    _check_warning(record, site, "which will raise a ValueError")
    _assert_same(result, func(**_arrays(values)))
    with option_context(OPTION, True), pytest.raises(ValueError, match="different"):
        func(**inputs)


@pytest.mark.parametrize("case", ["arrays", "labels", "default index"])
@pytest.mark.parametrize("site", list(WARNING_SITES))
def test_labels_warn_unchanged(site, case):
    # The same result with either rule: no warning, and the type of the result
    # changes only with the option on
    func, values = WARNING_SITES[site]
    if case == "arrays":
        inputs = _arrays(values)
    else:
        inputs = _labelled(values)
        if case == "default index":
            name = _second(values)
            inputs[name] = _series(values[name], pd.RangeIndex(4))
    expected = func(**_arrays(values))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = func(**inputs)
        with option_context(OPTION, True):
            result_on = func(**inputs)
    _assert_same(result, expected)
    if case != "arrays":
        expected = pd.Series(expected, index=LAB)
    _assert_same(result_on, expected)


@pytest.mark.parametrize("site", list(WARNING_SITES))
def test_labels_warn_shuffled_default_index(site):
    func, values = WARNING_SITES[site]
    name = _second(values)
    inputs = _labelled(values, pd.RangeIndex(4))
    inputs[name] = inputs[name].iloc[PERM]
    by_position = _arrays(values)
    by_position[name] = by_position[name][PERM]
    with pytest.warns(LabelMatchingWarning, match="labels of"):
        result = func(**inputs)
    _assert_same(result, func(**by_position))
    with option_context(OPTION, True):
        result = func(**inputs)
    expected = func(**_arrays(values))[PERM]
    _assert_same(result, pd.Series(expected, index=PERM))


@pytest.mark.parametrize("site", list(WARNING_SITES))
def test_labels_warn_series_columns(site):
    # A Series next to a DataFrame is paired with the columns: by position as
    # before, with a warning for labels in another order, and by label with
    # the option on
    func, values = WARNING_SITES[site]
    inputs, first, second = _frame_and_series(site, values)
    expected = func(**_to_numpy(inputs))
    reordered = dict(inputs, **{second: inputs[second].iloc[::-1]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = func(**inputs)
        with option_context(OPTION, True):
            result_on = func(**inputs)
            result_reordered_on = func(**reordered)
    _assert_same(result, expected)
    expected_on = pd.DataFrame(expected, index=LAB, columns=["u", "v"])
    pd.testing.assert_frame_equal(result_on, expected_on, rtol=1e-13)
    pd.testing.assert_frame_equal(result_reordered_on, expected_on, rtol=1e-13)
    with pytest.warns(LabelMatchingWarning) as record:
        result = func(**reordered)
    func_name = site.split(" ")[0]
    _check_warning(record, func_name, f"{second}.index has the labels of")
    _assert_same(result, func(**_to_numpy(reordered)))


def test_labels_solve_power():
    # solve_power for the power passes the inputs to power
    es = _series(ES)
    nobs1 = _series(NOBS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = smp.TTestIndPower().solve_power(es, nobs1.iloc[::-1], 0.05)
    expected = smp.TTestIndPower().power(ES, np.array(NOBS), 0.05)
    _assert_same(res, pd.Series(expected, index=LAB))

    with pytest.warns(LabelMatchingWarning) as record:
        res = smp.NormalIndPower().solve_power(es, nobs1.iloc[::-1], 0.05)
    _check_warning(record, "NormalIndPower.power", "nobs1.index has the labels of")
    _assert_same(res, smp.NormalIndPower().power(ES, np.array(NOBS[::-1]), 0.05))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("option", [False, True])
def test_labels_plot_power(close_figures, option):
    # plot_power passes the inputs to power: by label for TTestIndPower, and
    # for NormalIndPower by position with a warning or by label with the option
    nobs = _series(NOBS)
    ratio = _series([1.0, 2.0, 0.5, 3.0])
    reordered = ratio.iloc[::-1]
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = smp.TTestIndPower().plot_power(
            nobs=nobs, effect_size=[0.3], ratio=reordered
        )
    expected = smp.TTestIndPower().power(0.3, np.array(NOBS), 0.05, ratio=ratio)
    assert_allclose(fig.axes[0].lines[0].get_ydata(), expected, rtol=1e-13)

    with option_context(OPTION, option), warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = smp.NormalIndPower().plot_power(
            nobs=nobs, effect_size=[0.3, 0.5], ratio=reordered
        )
    assert len(rec) == (0 if option else 2)
    for w in rec:
        assert w.category is LabelMatchingWarning
        assert w.filename == __file__
    for line, es in zip(fig.axes[0].lines, [0.3, 0.5], strict=True):
        ratio_used = ratio.to_numpy() if option else reordered.to_numpy()
        expected = smp.NormalIndPower().power(es, np.array(NOBS), 0.05, ratio_used)
        assert_allclose(line.get_ydata(), expected, rtol=1e-13)


@pytest.mark.parametrize(
    "func, kwargs, name",
    [(*case, name) for case, name in zip(POWER_ALPHA, POWER_ALPHA_IDS, strict=True)],
    ids=POWER_ALPHA_IDS,
)
def test_power_alpha_nan_element(func, kwargs, name):
    alpha = np.array([np.nan, 0.05])
    if "TTest" in name or name == "ttest_power":
        # 0.15 returned a single nan for the whole array
        with pytest.raises(ValueError, match="alpha must be in the range"):
            func(alpha=alpha, **kwargs)
        return
    with pytest.warns(FutureWarning, match="A nan element of alpha"):
        power = func(alpha=alpha, **kwargs)
    assert np.isnan(power[0])
    assert_allclose(power[1], func(alpha=0.05, **kwargs), rtol=1e-13)


@pytest.mark.parametrize("cls", [smp.FTestPower, smp.FTestPowerF2])
@pytest.mark.parametrize("name", ["df_num", "df_denom"])
def test_ftest_power_some_df_not_positive(cls, name):
    kwargs = {"effect_size": 0.3, "df_num": 3, "df_denom": 40, "alpha": 0.05}
    df = np.array([0, -2, 5, 30])
    with pytest.warns(FutureWarning, match="not positive in some elements"):
        power = cls().power(**{**kwargs, name: df})
    assert_equal(np.isnan(power), [True, True, False, False])
    expected = cls().power(**{**kwargs, name: df[2:]})
    assert_allclose(power[2:], expected, rtol=1e-13)
    for bad in [0, -2, np.array([0, -2])]:
        with pytest.raises(ValueError, match="df_num and df_denom must be positive"):
            cls().power(**{**kwargs, name: bad})


@pytest.mark.parametrize("x, nc", [(True, 0.5), (1.5, True), ([True, False], 0.5)])
def test_nct_sf_bool_raises(x, nc):
    with pytest.raises(TypeError):
        smp.nct_sf(x, 10, nc)


@pytest.mark.parametrize(
    "cls", [smp.TTestPower, smp.TTestIndPower, smp.NormalIndPower]
)
def test_solve_power_unused_alternative(cls):
    # with effect_size=0 alpha is the power for every alternative
    with pytest.warns(FutureWarning, match="alternative='one-sided'"):
        with pytest.warns(HypothesisTestWarning):
            res = cls().solve_power(0, 30, None, 0.8, alternative="one-sided")
    assert res == 0.8
    with pytest.raises(ValueError, match="alternative must be one of"):
        cls().solve_power(0.3, 30, None, 0.8, alternative="one-sided")
    with pytest.raises(ValueError, match="alternative must be one of"):
        cls().solve_power(0, 30, 0.05, None, alternative="one-sided")
