"""
Tests of statsmodels.stats.multicomp

MultiComparison (Tukey HSD, Games-Howell, Dunnett's T3, allpairtest),
TukeyHSDResults, tukeyhsd and pairwise_tukeyhsd.

Created on Wed Mar 28 15:34:18 2012

Author: Josef Perktold
"""

from statsmodels.compat.python import asbytes

import inspect
from io import BytesIO
import warnings

import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_almost_equal,
    assert_equal,
)
import pandas as pd
import pytest
from scipy import stats

from statsmodels.stats._dunnett_t3 import _smm_ppf, _smm_sf
from statsmodels.stats.libqsturng import qsturng
from statsmodels.stats.multicomp import (
    MultiComparison,
    TukeyHSDResults,
    pairwise_tukeyhsd,
    pairwise_tukeyhsd_from_stats,
    tukeyhsd,
)
from statsmodels.stats.weightstats import CompareMeans
from statsmodels.tools.sm_exceptions import ValueWarning

ss = """\
  43.9  1   1
  39.0  1   2
  46.7  1   3
  43.8  1   4
  44.2  1   5
  47.7  1   6
  43.6  1   7
  38.9  1   8
  43.6  1   9
  40.0  1  10
  89.8  2   1
  87.1  2   2
  92.7  2   3
  90.6  2   4
  87.7  2   5
  92.4  2   6
  86.1  2   7
  88.1  2   8
  90.8  2   9
  89.1  2  10
  68.4  3   1
  69.3  3   2
  68.5  3   3
  66.4  3   4
  70.0  3   5
  68.1  3   6
  70.6  3   7
  65.2  3   8
  63.8  3   9
  69.2  3  10
  36.2  4   1
  45.2  4   2
  40.7  4   3
  40.5  4   4
  39.3  4   5
  40.3  4   6
  43.2  4   7
  38.7  4   8
  40.9  4   9
  39.7  4  10"""

# idx   Treatment StressReduction
ss2 = """\
1     mental               2
2     mental               2
3     mental               3
4     mental               4
5     mental               4
6     mental               5
7     mental               3
8     mental               4
9     mental               4
10    mental               4
11  physical               4
12  physical               4
13  physical               3
14  physical               5
15  physical               4
16  physical               1
17  physical               1
18  physical               2
19  physical               3
20  physical               3
21   medical               1
22   medical               2
23   medical               2
24   medical               2
25   medical               3
26   medical               2
27   medical               3
28   medical               1
29   medical               3
30   medical               1"""

ss3 = """\
1 24.5
1 23.5
1 26.4
1 27.1
1 29.9
2 28.4
2 34.2
2 29.5
2 32.2
2 30.1
3 26.1
3 28.3
3 24.3
3 26.2
3 27.8"""

ss5 = """\
2 - 3\t4.340\t0.691\t7.989\t***
2 - 1\t4.600\t0.951\t8.249\t***
3 - 2\t-4.340\t-7.989\t-0.691\t***
3 - 1\t0.260\t-3.389\t3.909\t-
1 - 2\t-4.600\t-8.249\t-0.951\t***
1 - 3\t-0.260\t-3.909\t3.389\t-
"""

# result in R: library(rstatix)
# games_howell_test(df, StressReduction ~ Treatment, conf.level = 0.99)
ss2_unequal = """\
1\tStressReduction\tmedical\tmental\t1.8888888888888888\t0.7123347940930316\t3.0654429836847461\t0.000196\t***
2\tStressReduction\tmedical\tphysical\t0.8888888888888888\t-0.8105797509636128\t2.5883575287413905\t0.206000\tns
3\tStressReduction\tmental\tphysical\t-1.0000000000000000\t-2.6647460755237473\t0.6647460755237473\t0.127000\tns
"""

cylinders = np.array(
    [
        8,
        8,
        8,
        8,
        8,
        8,
        8,
        8,
        8,
        8,
        4,
        8,
        8,
        8,
        8,
        8,
        8,
        8,
        8,
        8,
        4,
        6,
        6,
        6,
        4,
        4,
        4,
        4,
        4,
        4,
        6,
        8,
        8,
        8,
        8,
        4,
        4,
        4,
        4,
        8,
        8,
        8,
        8,
        6,
        6,
        6,
        6,
        4,
        4,
        4,
        4,
        6,
        6,
        6,
        6,
        4,
        4,
        4,
        4,
        4,
        8,
        4,
        6,
        6,
        8,
        8,
        8,
        8,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        6,
        6,
        4,
        6,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
    ]
)
cyl_labels = np.array(
    [
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "France",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "Japan",
        "USA",
        "USA",
        "USA",
        "Japan",
        "Germany",
        "France",
        "Germany",
        "Sweden",
        "Germany",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "Germany",
        "USA",
        "USA",
        "France",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "Germany",
        "Japan",
        "USA",
        "USA",
        "USA",
        "USA",
        "Germany",
        "Japan",
        "Japan",
        "USA",
        "Sweden",
        "USA",
        "France",
        "Japan",
        "Germany",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "USA",
        "Germany",
        "Japan",
        "Japan",
        "USA",
        "USA",
        "Japan",
        "Japan",
        "Japan",
        "Japan",
        "Japan",
        "Japan",
        "USA",
        "USA",
        "USA",
        "USA",
        "Japan",
        "USA",
        "USA",
        "USA",
        "Germany",
        "USA",
        "USA",
        "USA",
    ]
)

# accommodate recfromtxt for python 3.2, requires bytes
ss = asbytes(ss)
ss2 = asbytes(ss2)
ss3 = asbytes(ss3)
ss5 = asbytes(ss5)
ss2_unequal = asbytes(ss2_unequal)

dta = pd.read_csv(BytesIO(ss), sep=r"\s+", header=None, engine="python")
dta.columns = "Rust", "Brand", "Replication"
dta2 = pd.read_csv(BytesIO(ss2), sep=r"\s+", header=None, engine="python")
dta2.columns = "idx", "Treatment", "StressReduction"
dta2["Treatment"] = dta2["Treatment"].map(lambda v: v.encode("utf-8"))
dta3 = pd.read_csv(BytesIO(ss3), sep=r"\s+", header=None, engine="python")
dta3.columns = ["Brand", "Relief"]
dta5 = pd.read_csv(BytesIO(ss5), sep=r"\t", header=None, engine="python")
dta5.columns = ["pair", "mean", "lower", "upper", "sig"]
for col in ("pair", "sig"):
    dta5[col] = dta5[col].map(lambda v: v.encode("utf-8"))
sas_ = dta5.iloc[[1, 3, 2]]
games_howell_r_result = pd.read_csv(
    BytesIO(ss2_unequal), sep=r"\t", header=None, engine="python"
)
games_howell_r_result.columns = [
    "idx",
    "y",
    "group1",
    "group2",
    "meandiff",
    "lower",
    "upper",
    "pvalue",
    "sig",
]
for col in ("y", "group1", "group2", "sig"):
    games_howell_r_result[col] = games_howell_r_result[col].map(
        lambda v: v.encode("utf-8")
    )


def get_thsd(mci, alpha=0.05):
    var_ = np.var(mci.groupstats.groupdemean(), ddof=len(mci.groupsunique))
    means = mci.groupstats.groupmean
    nobs = mci.groupstats.groupnobs
    resi = tukeyhsd(
        means,
        nobs,
        var_,
        df=None,
        alpha=alpha,
        q_crit=qsturng(1 - alpha, len(means), (nobs - 1).sum()),
    )
    # print resi[4]
    var2 = (mci.groupstats.groupvarwithin() * (nobs - 1.0)).sum() / (nobs - 1.0).sum()
    # print nobs, (nobs - 1).sum()
    # print mci.groupstats.groupvarwithin()
    assert_almost_equal(var_, var2, decimal=14)
    return resi


class CheckTuckeyHSDMixin:

    @classmethod
    def setup_class_(cls):
        cls.mc = MultiComparison(cls.endog, cls.groups)
        if hasattr(cls, "use_var"):
            cls.res = cls.mc.tukeyhsd(alpha=cls.alpha, use_var=cls.use_var)
        else:
            cls.res = cls.mc.tukeyhsd(alpha=cls.alpha)

    def test_multicomptukey(self):
        assert_almost_equal(self.res.meandiffs, self.meandiff2, decimal=14)
        assert_almost_equal(self.res.confint, self.confint2, decimal=2)
        assert_equal(self.res.reject, self.reject2)

    def test_group_tukey(self):
        if hasattr(self, "use_var") and self.use_var == "unequal":
            # in unequal variance case, we feed groupvarwithin, no need to test total variance
            return
        res_t = get_thsd(self.mc, alpha=self.alpha)
        assert_almost_equal(res_t[4], self.confint2, decimal=2)

    def test_shortcut_function(self):
        # check wrapper function
        if hasattr(self, "use_var"):
            res = pairwise_tukeyhsd(
                self.endog, self.groups, alpha=self.alpha, use_var=self.use_var
            )
        else:
            res = pairwise_tukeyhsd(self.endog, self.groups, alpha=self.alpha)
        assert_almost_equal(res.confint, self.res.confint, decimal=14)

    @pytest.mark.smoke
    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_simultaneous_ci(self, close_figures):
        self.res._simultaneous_ci()
        reference = self.res.groupsunique[1]
        self.res.plot_simultaneous(comparison_name=reference)


class TestTuckeyHSD2(CheckTuckeyHSDMixin):

    @classmethod
    def setup_class(cls):
        # balanced case
        cls.endog = dta2["StressReduction"]
        cls.groups = dta2["Treatment"]
        cls.alpha = 0.05
        cls.setup_class_()  # in super

        # from R
        tukeyhsd2s = np.array(
            [
                1.5,
                1,
                -0.5,
                0.3214915,
                -0.1785085,
                -1.678509,
                2.678509,
                2.178509,
                0.6785085,
                0.01056279,
                0.1079035,
                0.5513904,
            ]
        ).reshape(3, 4, order="F")
        cls.meandiff2 = tukeyhsd2s[:, 0]
        cls.confint2 = tukeyhsd2s[:, 1:3]
        pvals = tukeyhsd2s[:, 3]
        cls.reject2 = pvals < 0.05

    def test_table_names_default_group_order(self):
        t = self.res._results_table
        # if the group_order parameter is not used, the groups should
        # be reported in alphabetical order
        expected_order = [
            (b"medical", b"mental"),
            (b"medical", b"physical"),
            (b"mental", b"physical"),
        ]
        for i in range(1, 4):
            first_group = t[i][0].data
            second_group = t[i][1].data
            assert_((first_group, second_group) == expected_order[i - 1])

    def test_table_names_custom_group_order(self):
        # if the group_order parameter is used, the groups should
        # be reported in the specified order
        mc = MultiComparison(
            self.endog, self.groups, group_order=[b"physical", b"medical", b"mental"]
        )
        res = mc.tukeyhsd(alpha=self.alpha)
        # print(res)
        t = res._results_table
        expected_order = [
            (b"physical", b"medical"),
            (b"physical", b"mental"),
            (b"medical", b"mental"),
        ]
        for i in range(1, 4):
            first_group = t[i][0].data
            second_group = t[i][1].data
            assert_((first_group, second_group) == expected_order[i - 1])

        frame = res.summary_frame()
        assert_equal(frame["p-adj"], res.pvalues)
        assert_equal(frame["meandiff"], res.meandiffs)
        # Why are we working with binary strings, old time numpy?
        group_t = [b"medical", b"mental", b"mental"]
        group_c = [b"physical", b"physical", b"medical"]
        assert frame["group_t"].to_list() == group_t
        assert frame["group_c"].to_list() == group_c


class TestTuckeyHSD2Pandas(TestTuckeyHSD2):

    @classmethod
    def setup_class(cls):
        super().setup_class()

        cls.endog = pd.Series(cls.endog)
        # we are working with bytes on python 3, not with strings in this case
        cls.groups = pd.Series(cls.groups, dtype=object)

    def test_incorrect_output(self):
        # too few groups
        with pytest.raises(ValueError):
            MultiComparison(np.array([1] * 10), [1, 2] * 4)
        # too many groups
        with pytest.raises(ValueError):
            MultiComparison(np.array([1] * 10), [1, 2] * 6)
        # just one group
        with pytest.raises(ValueError):
            MultiComparison(np.array([1] * 10), [1] * 10)

        # group_order does not select all observations, only one group left
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with pytest.raises(ValueError):
                MultiComparison(np.array([1] * 10), [1, 2] * 5, group_order=[1])

        # group_order does not select all observations,
        # we do tukey_hsd with reduced set of observations
        data = np.arange(15)
        groups = np.repeat([1, 2, 3], 5)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mod1 = MultiComparison(np.array(data), groups, group_order=[1, 2])
            assert_equal(len(w), 1)
            assert issubclass(w[0].category, UserWarning)

        res1 = mod1.tukeyhsd(alpha=0.01)
        mod2 = MultiComparison(np.array(data[:10]), groups[:10])
        res2 = mod2.tukeyhsd(alpha=0.01)

        attributes = [
            "confint",
            "data",
            "df_total",
            "groups",
            "groupsunique",
            "meandiffs",
            "q_crit",
            "reject",
            "reject2",
            "std_pairs",
            "variance",
        ]
        for att in attributes:
            err_msg = att + "failed"
            assert_allclose(
                getattr(res1, att), getattr(res2, att), rtol=1e-14, err_msg=err_msg
            )

        attributes = [
            "data",
            "datali",
            "groupintlab",
            "groups",
            "groupsunique",
            "ngroups",
            "nobs",
            "pairindices",
        ]
        for att in attributes:
            err_msg = att + "failed"
            assert_allclose(
                getattr(mod1, att), getattr(mod2, att), rtol=1e-14, err_msg=err_msg
            )


class TestTuckeyHSD2s(CheckTuckeyHSDMixin):
    @classmethod
    def setup_class(cls):
        # unbalanced case
        cls.endog = dta2["StressReduction"][3:29]
        cls.groups = dta2["Treatment"][3:29]
        cls.alpha = 0.01
        cls.setup_class_()

        # from R
        tukeyhsd2s = np.array(
            [
                1.8888888888888889,
                0.888888888888889,
                -1,
                0.2658549,
                -0.5908785,
                -2.587133,
                3.511923,
                2.368656,
                0.5871331,
                0.002837638,
                0.150456,
                0.1266072,
            ]
        ).reshape(3, 4, order="F")
        cls.meandiff2 = tukeyhsd2s[:, 0]
        cls.confint2 = tukeyhsd2s[:, 1:3]
        pvals = tukeyhsd2s[:, 3]
        cls.reject2 = pvals < 0.01


class TestTukeyHSD2sUnequal(CheckTuckeyHSDMixin):

    @classmethod
    def setup_class(cls):
        # Games-Howell test
        cls.endog = dta2["StressReduction"][3:29]
        cls.groups = dta2["Treatment"][3:29]
        cls.alpha = 0.01
        cls.use_var = "unequal"
        cls.setup_class_()

        # from R: library(rstatix)
        cls.meandiff2 = games_howell_r_result["meandiff"]
        cls.confint2 = (
            games_howell_r_result[["lower", "upper"]]
            .astype(float)
            .values.reshape((3, 2))
        )
        cls.reject2 = games_howell_r_result["sig"] == asbytes("***")


class TestTuckeyHSD3(CheckTuckeyHSDMixin):

    @classmethod
    def setup_class(cls):
        # SAS case
        cls.endog = dta3["Relief"]
        cls.groups = dta3["Brand"]
        cls.alpha = 0.05
        cls.setup_class_()
        # super(cls, cls).setup_class_()
        # CheckTuckeyHSD.setup_class_()
        cls.meandiff2 = sas_["mean"]
        cls.confint2 = sas_[["lower", "upper"]].astype(float).values.reshape((3, 2))
        cls.reject2 = sas_["sig"] == asbytes("***")


class TestTuckeyHSD4(CheckTuckeyHSDMixin):

    @classmethod
    def setup_class(cls):
        # unbalanced case verified in Matlab
        cls.endog = cylinders
        cls.groups = cyl_labels
        cls.alpha = 0.05
        cls.setup_class_()
        cls.res._simultaneous_ci()

        # from Matlab
        cls.halfwidth2 = np.array(
            [
                1.5228335685980883,
                0.9794949704444682,
                0.78673802805533644,
                2.3321237694566364,
                0.57355135882752939,
            ]
        )
        cls.meandiff2 = np.array(
            [
                0.22222222222222232,
                0.13333333333333375,
                0.0,
                2.2898550724637685,
                -0.088888888888888573,
                -0.22222222222222232,
                2.0676328502415462,
                -0.13333333333333375,
                2.1565217391304348,
                2.2898550724637685,
            ]
        )
        cls.confint2 = np.array(
            [
                -2.32022210717,
                2.76466655161,
                -2.247517583,
                2.51418424967,
                -3.66405224956,
                3.66405224956,
                0.113960166573,
                4.46574997835,
                -1.87278583908,
                1.6950080613,
                -3.529655688,
                3.08521124356,
                0.568180988881,
                3.5670847116,
                -3.31822643175,
                3.05155976508,
                0.951206924521,
                3.36183655374,
                -0.74487911754,
                5.32458926247,
            ]
        ).reshape(10, 2)
        cls.reject2 = np.array(
            [False, False, False, True, False, False, True, False, True, False]
        )

    def test_hochberg_intervals(self):
        assert_almost_equal(self.res.halfwidths, self.halfwidth2, 4)


@pytest.mark.smoke
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot(close_figures):
    # SMOKE test
    cylinders_adj = cylinders.astype(float)
    # avoid zero division, zero within variance in France and Sweden
    cylinders_adj[[10, 28]] += 0.05
    alpha = 0.05
    mc = MultiComparison(cylinders_adj, cyl_labels)
    resth = mc.tukeyhsd(alpha=alpha, use_var="equal")
    resgh = mc.tukeyhsd(alpha=alpha, use_var="unequal")
    resth.plot_simultaneous()
    resgh.plot_simultaneous()


def test_tukeyhsd_invalid_use_var_raises():
    cylinders_adj = cylinders.astype(float)
    cylinders_adj[[10, 28]] += 0.05
    mc = MultiComparison(cylinders_adj, cyl_labels)
    with pytest.raises(ValueError, match="use_var"):
        mc.tukeyhsd(use_var="not-a-use-var")


class TestDunnettT3:
    # R 4.5.3, data are dta2.iloc[3:29], x is StressReduction, g Treatment
    # ni <- tapply(x, g, length); xi <- tapply(x, g, mean)
    # s2i <- tapply(x, g, var); m <- 3
    # for pairs (mental, medical), (physical, medical), (physical, mental)
    #   A <- s2i[i] / ni[i] + s2i[j] / ni[j]
    #   t <- (xi[i] - xi[j]) / sqrt(A)
    #   df <- A^2 / (s2i[i]^2 / (ni[i]^2 * (ni[i] - 1))
    #                + s2i[j]^2 / (ni[j]^2 * (ni[j] - 1)))
    #   p <- psmm_sf(abs(t), m, df)
    #   q <- uniroot(function(q) psmm_sf(q, m, df) - alpha, c(0.5, 50),
    #                tol = 1e-13)$root
    #   ci <- xi[i] - xi[j] + c(-1, 1) * q * sqrt(A)
    meandiffs = [1.88888888888889, 0.888888888888889, -1]
    tvalues = [5.55747210368222, 1.79334335864888, -2.10632849249823]
    df = [13.9847203830091, 14.7647853847229, 13.0614653807399]
    pvalues = [0.000210597265165326, 0.244853628908946, 0.149387917798748]
    q_crit = {
        0.05: [2.6914129859905, 2.67393276823228, 2.71506658039917],
        0.01: [3.51700190538227, 3.48172827852556, 3.56505594289967],
    }
    confint = {
        0.05: [
            [0.974124048003703, 2.80365372977407],
            [-0.436473103757241, 2.21425088153502],
            [-2.28900434574616, 0.28900434574616],
        ],
        0.01: [
            [0.693520617606698, 3.08425716017108],
            [-0.836865170413678, 2.61464294819146],
            [-2.69254508762368, 0.692545087623679],
        ],
    }

    @classmethod
    def setup_class(cls):
        data = dta2.iloc[3:29]
        cls.mc = MultiComparison(data["StressReduction"], data["Treatment"])

    @pytest.mark.parametrize("alpha", [0.05, 0.01])
    def test_r(self, alpha):
        res = self.mc.dunnett_t3(alpha=alpha)
        assert_allclose(res.meandiffs, self.meandiffs, rtol=1e-12)
        assert_allclose(res.meandiffs / res.std_pairs, self.tvalues, rtol=1e-12)
        assert_allclose(res.df_total, self.df, rtol=1e-12)
        assert_allclose(res.pvalues, self.pvalues, rtol=1e-8)
        assert_allclose(res.q_crit, self.q_crit[alpha], rtol=1e-8)
        assert_allclose(res.confint, self.confint[alpha], rtol=1e-8)
        assert_equal(res.reject, [True, False, False])
        assert_equal(res.reject, res.pvalues < alpha)
        assert_equal(res.alpha, alpha)

    def test_pmcmrplus(self):
        # R 4.5.3, PMCMRplus 1.9.12, set.seed(1); dunnettT3Test(x, g)
        # PMCMRplus rounds the degrees of freedom and pmvt has an absolute
        # error of about 1e-3 with the default settings, so these are not
        # accurate references. The p-values are compared with the exact
        # p-values for the rounded degrees of freedom.
        pvalues = [0.000162464294426234, 0.244207785973616920, 0.149537580996924]
        res = self.mc.dunnett_t3()
        tvalues = res.meandiffs / res.std_pairs
        pval_round = _smm_sf(np.abs(tvalues), 3, np.round(res.df_total))
        assert_allclose(pval_round, pvalues, atol=1e-3)

    def test_summary(self):
        res = self.mc.dunnett_t3()
        assert "Dunnett T3, FWER=0.05" in str(res.summary())
        frame = res.summary_frame()
        assert_equal(frame["group_t"].tolist(), [b"mental", b"physical", b"physical"])
        assert_equal(frame["group_c"].tolist(), [b"medical", b"medical", b"mental"])
        assert_allclose(frame["p-adj"], self.pvalues, rtol=1e-8)

    @pytest.mark.parametrize("alpha", [1.5, 0.0, np.nan])
    def test_alpha_error(self, alpha):
        with pytest.raises(ValueError, match="alpha"):
            self.mc.dunnett_t3(alpha=alpha)

    def test_alpha_type_error(self):
        with pytest.raises(TypeError, match="alpha"):
            self.mc.dunnett_t3(alpha="0.05")

    @pytest.mark.parametrize("container", [list, pd.Series])
    def test_input_types(self, container):
        data = dta2.iloc[3:29]
        endog = container(data["StressReduction"].to_numpy())
        groups = container(data["Treatment"].to_numpy())
        res = MultiComparison(endog, groups).dunnett_t3()
        assert_allclose(res.pvalues, self.pvalues, rtol=1e-8)
        assert_allclose(res.confint, self.confint[0.05], rtol=1e-8)


def test_dunnett_t3_two_groups():
    # with two groups the T3 test is the Welch t test, which is the same as
    # the Games-Howell test
    data = dta2.iloc[3:29]
    data = data[data["Treatment"] != b"physical"]
    mc = MultiComparison(data["StressReduction"], data["Treatment"])
    res = mc.dunnett_t3(alpha=0.1)
    res_gh = mc.tukeyhsd(alpha=0.1, use_var="unequal")
    assert_allclose(res.pvalues, res_gh.pvalues, rtol=1e-8)
    assert_allclose(res.confint, res_gh.confint, rtol=1e-8)
    assert_equal(res.reject, res_gh.reject)


def test_dunnett_t3_plot_simultaneous():
    data = dta2.iloc[3:29]
    res = MultiComparison(data["StressReduction"], data["Treatment"]).dunnett_t3()
    with pytest.raises(NotImplementedError, match="Dunnett's T3"):
        res.plot_simultaneous()


def test_dunnett_t3_single_observation():
    # the variance of a group with one observation is undefined
    endog = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.5])
    groups = np.array(["a"] * 4 + ["b"] * 4 + ["c"])
    mc = MultiComparison(endog, groups)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = mc.dunnett_t3()
    frame = res.summary_frame()
    single = (frame["group_t"] == "c") | (frame["group_c"] == "c")
    assert single.sum() == 2
    assert np.isnan(res.pvalues[single]).all()
    assert np.isnan(res.confint[single]).all()
    assert not res.reject[single].any()
    assert np.isfinite(res.pvalues[~single]).all()
    # the undefined pairs are kept in the number of comparisons
    tvalue = res.meandiffs[~single] / res.std_pairs[~single]
    df = res.df_total[~single]
    assert_allclose(res.pvalues[~single], _smm_sf(np.abs(tvalue), 3, df), rtol=1e-12)
    assert_allclose(res.q_crit[~single], _smm_ppf(0.95, 3, df), rtol=1e-12)


def test_dunnett_t3_zero_variance():
    # France and Sweden have zero variance, their comparison is undefined
    mc = MultiComparison(cylinders.astype(float), cyl_labels)
    res = mc.dunnett_t3()
    frame = res.summary_frame()
    undefined = (frame["group_c"] == "France") & (frame["group_t"] == "Sweden")
    assert undefined.sum() == 1
    assert np.isnan(res.pvalues[undefined]).all()
    assert np.isnan(res.confint[undefined]).all()
    assert not res.reject[undefined].any()
    assert np.isfinite(res.pvalues[~undefined]).all()
    assert np.isfinite(res.confint[~undefined]).all()


@pytest.mark.matplotlib
@pytest.mark.parametrize("use_var", ["equal", "unequal"])
def test_halfwidths_two_groups(use_var, close_figures):
    # with two groups, both half widths are half of the critical difference
    # of the two-sided t test, pooled or Welch, at level alpha
    data = dta2.iloc[3:29]
    data = data[data["Treatment"] != b"physical"]
    endog, groups = data["StressReduction"], data["Treatment"]
    res = pairwise_tukeyhsd(endog, groups, alpha=0.1, use_var=use_var)
    fig = res.plot_simultaneous(comparison_name=b"mental")

    x = [endog[groups == g].to_numpy() for g in (b"medical", b"mental")]
    usevar = "pooled" if use_var == "equal" else "unequal"
    ttest = CompareMeans.from_data(x[1], x[0]).ttest_ind(usevar=usevar)
    tcrit = stats.t.isf(0.05, ttest[2])
    se = (x[1].mean() - x[0].mean()) / ttest[0]
    halfwidth = tcrit * se / 2
    assert res.halfwidths.shape == (2,)
    assert_allclose(res.halfwidths, [halfwidth, halfwidth], rtol=1e-10)
    # the upper ends of the intervals of the group means
    means = np.array([xi.mean() for xi in x])
    assert_allclose(means + res.halfwidths, means + halfwidth, rtol=1e-10)
    # the plotted intervals, these do not depend on the shape
    for container in fig.axes[0].containers:
        _, _, (bars,) = container.lines
        segments = np.array(bars.get_segments())
        width = segments[:, 1, 0] - segments[:, 0, 0]
        assert_allclose(width, 2 * halfwidth, rtol=1e-10)


def test_public_names():
    # the promoted names are public in statsmodels.stats.multicomp and
    # tukeyhsd in statsmodels.stats.api, no warning
    rng = np.random.default_rng(1234)
    endog = rng.standard_normal(30)
    groups = np.repeat(list("abc"), 10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from statsmodels.stats.api import tukeyhsd as api_tukeyhsd

        res = MultiComparison(endog, groups).tukeyhsd()
        res2 = pairwise_tukeyhsd(endog, groups)
    assert api_tukeyhsd is tukeyhsd
    assert isinstance(res, TukeyHSDResults)
    assert isinstance(res2, TukeyHSDResults)


def test_tukeyhsd_alpha_range():
    # an out-of-range alpha used to flow into the reject decision silently
    rs = np.random.RandomState(12345)
    endog = rs.standard_normal(30)
    groups = np.repeat(list("abc"), 10)
    # 0 and 1 warn, see test_tukeyhsd_alpha_end_points_warn
    for alpha in (-0.5, 1.5, np.nan):
        with pytest.raises(ValueError, match="alpha must be in the range"):
            MultiComparison(endog, groups).tukeyhsd(alpha=alpha)
        with pytest.raises(ValueError, match="alpha must be in the range"):
            pairwise_tukeyhsd(endog, groups, alpha=alpha)
    # alphas inside the range are accepted, a smaller alpha gives wider
    # confidence intervals
    widths = []
    for alpha in (0.01, np.float32(0.1), 0.5):
        res = MultiComparison(endog, groups).tukeyhsd(alpha=alpha)
        assert res.reject.shape == (3,)
        widths.append(np.diff(res.confint, axis=1))
    assert np.all(widths[0] > widths[1])
    assert np.all(widths[1] > widths[2])


# Four groups with unequal sizes and unequal variances
Y4 = np.array(
    [
        10.3, 10.1, 9.5, 10.1, 9.8, 10.6, 10.2, 10.9,
        12.4, 10.0, 10.2, 9.9, 10.6, 12.3, 8.4, 9.6, 10.1, 12.7, 12.5, 10.6,
        12.2, 11.7, 12.9, 13.3, 11.9, 12.4, 11.9, 12.0, 11.8, 11.3, 12.2, 11.8,
        11.4, 12.4, 11.5,
        9.0, 9.3, 8.7, 13.9, 12.1, 11.6, 10.0, 10.5, 11.4, 6.5,
    ]
)  # fmt: skip
NOBS4 = np.array([8, 12, 15, 10])
G4 = np.repeat(["A", "B", "C", "D"], NOBS4)
PAIRS4 = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("B", "D"), ("C", "D")]

# R 4.6.2, y and g as Y4 and G4, g a factor
# m <- tapply(y, g, mean); v <- tapply(y, g, var); n <- tapply(y, g, length)
# mse <- sum((n - 1) * v) / sum(n - 1)
MEANS4_R = np.array([10.1875, 10.775, 12.0466666666667, 10.3])
VAR4_R = np.array(
    [0.189821428571429, 1.89840909090909, 0.296952380952381, 4.32444444444444]
)
MSE4_R = 1.59240447154472

# R 4.6.2, TukeyHSD(aov(y ~ g), conf.level = 1 - alpha)$g: diff, lwr, upr,
# p adj
TUKEY4_R = {
    0.05: [
        (0.587499999999999, -0.954750651739265, 2.12975065173926, 0.738762140827866),
        (1.85916666666667, 0.379891808174516, 3.33844152515881, 0.00871828815111619),
        (0.112499999999997, -1.49025389209117, 1.71525389209117, 0.997606328903242),
        (1.27166666666667, -0.0369764062943805, 2.58030973962771, 0.0595370062994772),
        (-0.475000000000001, -1.92175935250316, 0.971759352503158, 0.815616732747715),
        (-1.74666666666667, -3.12609758491961, -0.367235748413729, 0.00813871358769569),
    ],
    0.01: [
        (0.587499999999999, -1.32167835454301, 2.49667835454301, 0.738762140827866),
        (1.85916666666667, 0.0279471193979277, 3.6903862139354, 0.00871828815111619),
        (0.112499999999997, -1.87157634646755, 2.09657634646754, 0.997606328903242),
        (1.27166666666667, -0.34832488652366, 2.89165821985699, 0.0595370062994772),
        (-0.475000000000001, -2.26596804849246, 1.31596804849246, 0.815616732747715),
        (-1.74666666666667, -3.45428769943842, -0.0390456338949197, 0.00813871358769569),
    ],
}

# R 4.6.2, Games-Howell from its definition, m, v, n as above, k = 4
# for (i in 1:3) for (j in (i + 1):4) {
#   d <- m[j] - m[i]; se <- sqrt(v[i] / n[i] + v[j] / n[j])
#   df <- se^4 / ((v[i] / n[i])^2 / (n[i] - 1) + (v[j] / n[j])^2 / (n[j] - 1))
#   p <- ptukey(abs(d) / se * sqrt(2), k, df, lower.tail = FALSE)
#   crit <- qtukey(1 - alpha, k, df) / sqrt(2)
#   c(d, d - crit * se, d + crit * se, p, df)
# }
# The p-values agree with PMCMRplus 1.9.12, gamesHowellTest(y, g), to 3e-9.
GAMES_HOWELL4_R = {
    0.05: [
        (0.5875, -0.651676122635887, 1.82667612263589, 0.532508677230724, 14.0504294857807),
        (1.85916666666667, 1.2677915579072, 2.45054177542613, 3.65046815220538e-07, 17.4721714535671),
        (0.112500000000001, -1.95470081770549, 2.17970081770549, 0.99824276368791, 9.97611740086216),
        (1.27166666666667, 0.0426316023785533, 2.50070173095478, 0.0415624195837292, 13.7560237841422),
        (-0.475, -2.68774661586136, 1.73774661586136, 0.924726952702968, 15.1324306163426),
        (-1.74666666666667, -3.81052223085307, 0.317188897519741, 0.10442057781758, 9.82963844516328),
    ],
    0.01: [
        (0.5875, -1.01633742658998, 2.19133742658998, 0.532508677230724, 14.0504294857807),
        (1.85916666666667, 1.10421827660957, 2.61411505672376, 3.65046815220538e-07, 17.4721714535671),
        (0.112500000000001, -2.64437823487626, 2.86937823487626, 0.99824276368791, 9.97611740086216),
        (1.27166666666667, -0.32147690465271, 2.86481023798604, 0.0415624195837292, 13.7560237841422),
        (-0.475, -3.32442925995778, 2.37442925995779, 0.924726952702968, 15.1324306163426),
        (-1.74666666666667, -4.5034472243492, 1.01011389101586, 0.10442057781758, 9.82963844516328),
    ],
}  # fmt: skip


def _assert_confint_r(confint, expected):
    # the centers of the intervals are the mean differences; the half
    # widths use R's qtukey, which is accurate to about 1e-7
    expected = np.asarray(expected)
    assert_allclose(confint.mean(1), expected[:, 0], rtol=1e-12)
    halfwidths = (expected[:, 2] - expected[:, 1]) / 2
    assert_allclose(np.diff(confint, axis=1)[:, 0] / 2, halfwidths, rtol=1e-7)


@pytest.mark.parametrize("alpha", [0.05, 0.01])
def test_tukeyhsd_r(alpha):
    # Tukey-Kramer for unequal group sizes
    res = MultiComparison(Y4, G4).tukeyhsd(alpha=alpha)
    expected = np.array(TUKEY4_R[alpha])
    assert_allclose(res.meandiffs, expected[:, 0], rtol=1e-12)
    _assert_confint_r(res.confint, expected)
    assert_allclose(res.pvalues, expected[:, 3], rtol=1e-6)
    assert_equal(res.reject, expected[:, 3] < alpha)
    assert_equal(res.reject2, res.reject)
    assert_allclose(res.variance, MSE4_R, rtol=1e-12)
    assert_equal(res.df_total, 41)
    assert_equal(res.df_total_hsd, 41)
    i, j = np.triu_indices(4, 1)
    se = np.sqrt(MSE4_R * (1 / NOBS4[i] + 1 / NOBS4[j]))
    # std_pairs is on the scale of the studentized range
    assert_allclose(res.std_pairs, se / np.sqrt(2), rtol=1e-12)
    q_crit = stats.studentized_range.ppf(1 - alpha, 4, 41)
    assert_allclose(res.q_crit, q_crit, rtol=1e-12)
    assert_equal(res.alpha, alpha)
    assert_equal(res.group_c, [p[0] for p in PAIRS4])
    assert_equal(res.group_t, [p[1] for p in PAIRS4])

    frame = res.summary_frame()
    assert_equal(frame["group_c"].to_list(), [p[0] for p in PAIRS4])
    assert_equal(frame["group_t"].to_list(), [p[1] for p in PAIRS4])
    assert_allclose(frame["meandiff"], expected[:, 0], rtol=1e-12)
    assert_allclose(frame["p-adj"], expected[:, 3], rtol=1e-6)
    _assert_confint_r(frame[["lower", "upper"]].to_numpy(), expected)
    assert_equal(frame["reject"].to_numpy(), expected[:, 3] < alpha)


def test_tukeyhsd_scipy():
    samples = [Y4[G4 == g] for g in "ABCD"]
    res = MultiComparison(Y4, G4).tukeyhsd()
    ref = stats.tukey_hsd(*samples)
    ci = ref.confidence_interval(0.95)
    i, j = np.triu_indices(4, 1)
    # scipy's statistic[j, i] is the mean of group j minus the mean of group i
    assert_allclose(res.meandiffs, ref.statistic[j, i], rtol=1e-12)
    assert_allclose(res.pvalues, ref.pvalue[i, j], rtol=1e-10)
    assert_allclose(res.confint[:, 0], ci.low[j, i], rtol=1e-10)
    assert_allclose(res.confint[:, 1], ci.high[j, i], rtol=1e-10)


@pytest.mark.parametrize("alpha", [0.05, 0.01])
def test_games_howell_r(alpha):
    res = MultiComparison(Y4, G4).tukeyhsd(alpha=alpha, use_var="unequal")
    expected = np.array(GAMES_HOWELL4_R[alpha])
    assert_allclose(res.meandiffs, expected[:, 0], rtol=1e-12)
    _assert_confint_r(res.confint, expected)
    # R's ptukey has an absolute error of about 1e-11 in the far tail
    assert_allclose(res.pvalues, expected[:, 3], rtol=1e-6, atol=1e-10)
    assert_equal(res.reject, expected[:, 3] < alpha)
    assert_allclose(res.df_total, expected[:, 4], rtol=1e-12)
    assert_allclose(res.variance, VAR4_R, rtol=1e-12)
    i, j = np.triu_indices(4, 1)
    se = np.sqrt(VAR4_R[i] / NOBS4[i] + VAR4_R[j] / NOBS4[j])
    assert_allclose(res.std_pairs, se / np.sqrt(2), rtol=1e-12)
    # the critical value of each pair uses the degrees of freedom of the pair
    q_crit = (expected[:, 2] - expected[:, 0]) / (se / np.sqrt(2))
    assert_allclose(res.q_crit, q_crit, rtol=1e-7)


@pytest.mark.skipif(
    "equal_var" not in inspect.signature(stats.tukey_hsd).parameters,
    reason="Games-Howell in scipy.stats.tukey_hsd is newer than the minimum SciPy",
)
def test_games_howell_scipy():
    samples = [Y4[G4 == g] for g in "ABCD"]
    res = MultiComparison(Y4, G4).tukeyhsd(use_var="unequal")
    ref = stats.tukey_hsd(*samples, equal_var=False)
    ci = ref.confidence_interval(0.95)
    i, j = np.triu_indices(4, 1)
    assert_allclose(res.pvalues, ref.pvalue[i, j], rtol=1e-8)
    assert_allclose(res.confint[:, 0], ci.low[j, i], rtol=1e-8)
    assert_allclose(res.confint[:, 1], ci.high[j, i], rtol=1e-8)


@pytest.mark.parametrize("form", ["list", "series", "categorical", "integer"])
def test_multicomparison_input_forms(form):
    index = pd.date_range("2000-01-01", periods=Y4.shape[0], freq="D")
    labels = ["A", "B", "C", "D"]
    if form == "list":
        data, groups = Y4.tolist(), G4.tolist()
    elif form == "series":
        data, groups = pd.Series(Y4, index=index), pd.Series(G4, index=index)
    elif form == "categorical":
        # the groups are sorted by their labels, not by the categories
        data = Y4
        groups = pd.Categorical(G4, categories=["D", "C", "B", "A"])
    else:
        labels = [1, 2, 3, 4]
        data, groups = Y4, np.repeat(labels, NOBS4)
    mc = MultiComparison(data, groups)
    assert_equal(mc.groupsunique, labels)
    assert_equal(mc.nobs, 45)
    assert_equal(mc.ngroups, 4)
    for k in range(4):
        assert_allclose(mc.datali[k], Y4[G4 == "ABCD"[k]], rtol=1e-15)
    res = mc.tukeyhsd()
    expected = np.array(TUKEY4_R[0.05])
    assert_allclose(res.meandiffs, expected[:, 0], rtol=1e-12)
    _assert_confint_r(res.confint, expected)
    assert_allclose(res.pvalues, expected[:, 3], rtol=1e-6)


def test_group_order():
    order = ["C", "A", "D", "B"]
    mc = MultiComparison(Y4, G4, group_order=order)
    assert_equal(mc.groupsunique, order)
    res = mc.tukeyhsd()
    expected = np.array(TUKEY4_R[0.05])
    means = dict(zip("ABCD", MEANS4_R, strict=True))
    for k, (c, t) in enumerate(zip(res.group_c, res.group_t, strict=True)):
        # the pairs follow group_order
        i, j = np.triu_indices(4, 1)
        assert_equal((c, t), (order[i[k]], order[j[k]]))
        row = expected[PAIRS4.index(tuple(sorted((c, t))))]
        assert_allclose(res.meandiffs[k], means[t] - means[c], rtol=1e-12)
        assert_allclose(res.pvalues[k], row[3], rtol=1e-6)
        # the half width of the interval does not depend on the order
        assert_allclose(np.diff(res.confint[k]), row[2] - row[1], rtol=1e-7)


def test_group_order_errors():
    with pytest.raises(ValueError, match="group_order value 'E' not found"):
        MultiComparison(Y4, G4, group_order=["A", "E", "B"])
    # observations of groups not in group_order are dropped
    with pytest.warns(ValueWarning, match="dropping observations"):
        mc = MultiComparison(Y4, G4, group_order=["D", "B", "C"])
    assert_equal(mc.nobs, 37)
    samples = [Y4[G4 == g] for g in "DBC"]
    ref = stats.tukey_hsd(*samples)
    res = mc.tukeyhsd()
    i, j = np.triu_indices(3, 1)
    assert_allclose(res.pvalues, ref.pvalue[i, j], rtol=1e-10)
    assert_allclose(res.meandiffs, ref.statistic[j, i], rtol=1e-12)


# R 4.6.2, four groups of six observations, mean square error 1.3
# m <- c(10.2, 11.0, 12.1, 10.5); se <- sqrt(1.3 / 6); df <- 4 * (6 - 1)
# for (i in 1:3) for (j in (i + 1):4) {
#   d <- m[j] - m[i]; crit <- qtukey(0.95, 4, df)
#   c(d, d - crit * se, d + crit * se,
#     ptukey(abs(d) / se, 4, df, lower.tail = FALSE))
# }
BALANCED_R = np.array(
    [
        (0.800000000000001, -1.04248533531248, 2.64248533531248, 0.624671154999092),
        (1.9, 0.0575146646875229, 3.74248533531248, 0.0417699455288324),
        (0.300000000000001, -1.54248533531248, 2.14248533531248, 0.967726102527492),
        (1.1, -0.742485335312478, 2.94248533531248, 0.36416889887408),
        (-0.5, -2.34248533531248, 1.34248533531248, 0.871513985977548),
        (-1.6, -3.44248533531248, 0.242485335312478, 0.103288767315453),
    ]
)
# qtukey(0.95, 4, 20)
QCRIT_BALANCED_R = 3.95829346145039


@pytest.mark.parametrize("nobs", [6, np.array([6, 6, 6, 6])])
def test_tukeyhsd_function_balanced(nobs):
    means = [10.2, 11.0, 12.1, 10.5]
    res = tukeyhsd(means, nobs, 1.3)
    pairs, reject, meandiffs, std_pairs, confint, q_crit, df_total, reject2, pvalues = res
    assert_equal(pairs[0], [0, 0, 0, 1, 1, 2])
    assert_equal(pairs[1], [1, 2, 3, 2, 3, 3])
    assert_allclose(meandiffs, BALANCED_R[:, 0], rtol=1e-12)
    _assert_confint_r(confint, BALANCED_R)
    assert_allclose(pvalues, BALANCED_R[:, 3], rtol=1e-6)
    assert_allclose(q_crit, QCRIT_BALANCED_R, rtol=1e-7)
    assert_allclose(std_pairs, np.sqrt(1.3 / 6), rtol=1e-12)
    assert_equal(df_total, 20)
    assert_equal(reject, BALANCED_R[:, 3] < 0.05)
    assert_equal(reject2, reject)

    # a given critical value is used for the decisions and the intervals
    res = tukeyhsd(means, nobs, 1.3, q_crit=3.0)
    halfwidth = 3.0 * np.sqrt(1.3 / 6)
    assert_allclose(res[4][:, 0], BALANCED_R[:, 0] - halfwidth, rtol=1e-12)
    assert_allclose(res[4][:, 1], BALANCED_R[:, 0] + halfwidth, rtol=1e-12)
    assert_equal(res[1], np.abs(BALANCED_R[:, 0]) > halfwidth)
    assert_allclose(res[8], BALANCED_R[:, 3], rtol=1e-6)


@pytest.mark.parametrize("alpha", [0.05, 0.01])
def test_tukeyhsd_function_summary_statistics(alpha):
    # unequal group sizes and the pooled variance: Tukey-Kramer
    res = tukeyhsd(MEANS4_R, NOBS4, MSE4_R, alpha=alpha)
    expected = np.array(TUKEY4_R[alpha])
    assert_allclose(res[2], expected[:, 0], rtol=1e-12)
    _assert_confint_r(res[4], expected)
    assert_allclose(res[8], expected[:, 3], rtol=1e-6)
    assert_equal(res[1], expected[:, 3] < alpha)
    assert_equal(res[6], 41)
    # the degrees of freedom of each group can be given
    res_df = tukeyhsd(MEANS4_R, NOBS4, MSE4_R, df=NOBS4 - 1, alpha=alpha)
    assert_allclose(res_df[4], res[4], rtol=1e-13)

    # group variances: Games-Howell
    res = tukeyhsd(MEANS4_R, NOBS4, VAR4_R, alpha=alpha)
    expected = np.array(GAMES_HOWELL4_R[alpha])
    assert_allclose(res[2], expected[:, 0], rtol=1e-12)
    _assert_confint_r(res[4], expected)
    # R's ptukey has an absolute error of about 1e-11 in the far tail
    assert_allclose(res[8], expected[:, 3], rtol=1e-6, atol=1e-10)
    assert_allclose(res[6], expected[:, 4], rtol=1e-12)
    assert_equal(res[1], expected[:, 3] < alpha)


def _bonferroni(pvals):
    return np.minimum(pvals * len(pvals), 1)


def _sidak(pvals):
    with np.errstate(divide="ignore"):  # a p-value of 1
        return -np.expm1(len(pvals) * np.log1p(-pvals))


def _holm(pvals):
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.maximum.accumulate(pvals[order] * np.arange(n, 0, -1))
    out = np.empty(n)
    out[order] = np.minimum(adj, 1)
    return out


def _fdr_bh(pvals):
    n = len(pvals)
    order = np.argsort(pvals)
    adj = pvals[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1)
    return out


def welch_ttest(x1, x2):
    return stats.ttest_ind(x1, x2, equal_var=False)


@pytest.mark.parametrize(
    "method, correction",
    [("bonf", _bonferroni), ("holm", _holm), ("sidak", _sidak), ("fdr_bh", _fdr_bh)],
)
@pytest.mark.parametrize(
    "testfunc", [stats.ttest_ind, welch_ttest, stats.mannwhitneyu]
)
def test_allpairtest(testfunc, method, correction):
    alpha = 0.1
    mc = MultiComparison(Y4, G4)
    table, results, resarr = mc.allpairtest(testfunc, alpha=alpha, method=method)
    res, reject, pvals_corrected, alpha_sidak, alpha_bonf = results
    expected = np.array(
        [tuple(testfunc(Y4[G4 == a], Y4[G4 == b])) for a, b in PAIRS4]
    )
    assert_allclose(res, expected, rtol=1e-13)
    pvals_expected = correction(expected[:, 1])
    assert_allclose(pvals_corrected, pvals_expected, rtol=1e-12)
    if method == "sidak":
        assert_equal(reject, expected[:, 1] <= alpha_sidak)
    else:
        assert_equal(reject, pvals_expected <= alpha)
    assert_allclose(alpha_sidak, 1 - (1 - alpha) ** (1 / 6), rtol=1e-12)
    assert_allclose(alpha_bonf, alpha / 6, rtol=1e-12)

    assert_equal(resarr.dtype.names, table.data[0])
    assert_equal(resarr["group1"], [p[0] for p in PAIRS4])
    assert_equal(resarr["group2"], [p[1] for p in PAIRS4])
    # the array and the table are rounded to four decimals
    assert_allclose(resarr["stat"], expected[:, 0], atol=5e-5)
    assert_allclose(resarr["pval"], expected[:, 1], atol=5e-5)
    assert_allclose(resarr["pval_corr"], pvals_expected, atol=5e-5)
    assert_equal(resarr["reject"], reject)
    for row, rec in zip(table.data[1:], resarr, strict=True):
        assert_equal(tuple(row), tuple(rec))
    assert testfunc.__name__ in table.title


def test_tukeyhsd_summary():
    res = MultiComparison(Y4, G4).tukeyhsd()
    table = res.summary()
    assert str(res) == str(table)
    expected = np.array(TUKEY4_R[0.05])
    rows = table.data[1:]
    assert_equal([r[0] for r in rows], [p[0] for p in PAIRS4])
    assert_equal([r[1] for r in rows], [p[1] for p in PAIRS4])
    values = np.array([r[2:6] for r in rows], dtype=float)
    # meandiff, p-adj, lower and upper rounded to four decimals
    assert_allclose(values[:, 0], expected[:, 0], atol=5e-5)
    assert_allclose(values[:, 1], expected[:, 3], atol=5e-5)
    assert_allclose(values[:, 2:], expected[:, 1:3], atol=5e-5)
    assert_equal([bool(r[6]) for r in rows], expected[:, 3] < 0.05)


# Three groups of six observations
Y3 = np.array(
    [
        9.5, 11.5, 8.8, 10.9, 10.5, 10.9,
        13.4, 13.0, 10.4, 9.8, 12.3, 10.5,
        13.0, 13.8, 11.4, 10.9, 13.3, 13.0,
    ]
)  # fmt: skip
G3 = np.repeat(["A", "B", "C"], 6)
# R 4.6.2, TukeyHSD(aov(y ~ g))$g[, "p adj"] for B-A, C-A, C-B:
# 0.239813968346003, 0.019419068293365, 0.369676764028357
MEANS3_R = np.array([10.35, 11.5666666666667, 12.5666666666667])
VAR3_R = np.array([1.015, 2.31466666666667, 1.31466666666667])
MSE3_R = 1.54811111111111
# qtukey(0.95, 3, 15)
QCRIT3_R = 3.67337762497445


def _errorbars(ax, vertical=False):
    # group positions, means, half widths and color of the error bars of a
    # plot; the groups are on the y axis, or on the x axis if vertical
    out = []
    axis = int(vertical)
    for container in ax.containers:
        line, _, (bars,) = container.lines
        segments = np.array(bars.get_segments())
        halfwidths = (segments[:, 1, axis] - segments[:, 0, axis]) / 2
        xdata = np.asarray(line.get_xdata(), dtype=float)
        ydata = np.asarray(line.get_ydata(), dtype=float)
        pos, values = (xdata, ydata) if vertical else (ydata, xdata)
        out.append((pos, values, halfwidths, line.get_color()))
    return out


@pytest.mark.matplotlib
def test_plot_simultaneous(close_figures):
    import matplotlib.pyplot as plt

    res = MultiComparison(Y3, G3).tukeyhsd()
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    out = res.plot_simultaneous(ax=ax, figsize=None, xlabel="mean", ylabel="group")
    assert out is fig
    # the size of the figure is not changed without figsize
    assert_allclose(fig.get_size_inches(), [4.0, 3.0])
    # with equal group sizes, the half widths are half of the Tukey HSD
    hsd = QCRIT3_R * np.sqrt(MSE3_R / 6)
    assert_allclose(res.halfwidths, np.full(3, hsd / 2), rtol=1e-7)
    ((pos, xvalues, halfwidths, _),) = _errorbars(ax)
    assert_allclose(pos, [0, 1, 2])
    assert_allclose(xvalues, MEANS3_R, rtol=1e-12)
    assert_allclose(halfwidths, hsd / 2, rtol=1e-7)
    assert_equal([t.get_text() for t in ax.get_yticklabels()], ["", "A", "B", "C", ""])
    assert_allclose(ax.get_ylim(), [-1, 3])
    assert_equal((ax.get_xlabel(), ax.get_ylabel()), ("mean", "group"))

    fig = res.plot_simultaneous()
    assert_allclose(fig.get_size_inches(), [10, 6])


@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "name, significant",
    [("A", ["C"]), ("B", []), ("C", ["A"])],
)
def test_plot_simultaneous_comparison_name(name, significant, close_figures):
    from matplotlib.colors import to_rgba

    res = MultiComparison(Y3, G3).tukeyhsd()
    fig = res.plot_simultaneous(comparison_name=name)
    ax = fig.axes[0]
    # with equal group sizes, two intervals do not overlap if the pair is
    # significant in the Tukey HSD test, the groups that differ from name
    # are red, the other groups gray and name itself blue
    colors = {}
    for pos, xvalues, halfwidths, color in _errorbars(ax):
        assert_allclose(halfwidths, QCRIT3_R * np.sqrt(MSE3_R / 6) / 2, rtol=1e-7)
        for p, x in zip(pos, xvalues, strict=True):
            group = "ABC"[int(p)]
            assert_allclose(x, MEANS3_R[int(p)], rtol=1e-12)
            colors[group] = to_rgba(color)
    assert_equal(sorted(colors), ["A", "B", "C"])
    for group in "ABC":
        if group == name:
            expected = to_rgba("b")
        elif group in significant:
            expected = to_rgba("r")
        else:
            expected = to_rgba("0.5")
        assert_allclose(colors[group], expected)
    # dashed lines at the interval of name
    k = "ABC".index(name)
    hsd = QCRIT3_R * np.sqrt(MSE3_R / 6)
    dashed = [line.get_xdata()[0] for line in ax.lines if line.get_linestyle() == "--"]
    assert_allclose(dashed, MEANS3_R[k] + np.array([-1, 1]) * hsd / 2, rtol=1e-7)


@pytest.mark.matplotlib
def test_plot_simultaneous_unequal_var(close_figures):
    res = MultiComparison(Y3, G3).tukeyhsd(use_var="unequal")
    res.plot_simultaneous()
    # Hochberg and Tamhane's intervals with the group variances and the
    # critical value of the Tukey HSD test; for three groups the weight of
    # group i is (d_ij + d_ik - d_jk) / 2
    d = np.sqrt((VAR3_R[:, None] + VAR3_R) / 6)
    w = np.array(
        [
            (d[0, 1] + d[0, 2] - d[1, 2]) / 2,
            (d[0, 1] + d[1, 2] - d[0, 2]) / 2,
            (d[0, 2] + d[1, 2] - d[0, 1]) / 2,
        ]
    )
    assert_allclose(res.halfwidths, QCRIT3_R / np.sqrt(2) * w, rtol=1e-7)


@pytest.mark.matplotlib
def test_plot_simultaneous_invalid_comparison_name(close_figures):
    res = MultiComparison(Y3, G3).tukeyhsd()
    with pytest.raises(ValueError, match="comparison_name not found"):
        res.plot_simultaneous(comparison_name="D")


def _dashed(ax):
    return [
        (line.get_xdata(), line.get_ydata())
        for line in ax.lines
        if line.get_linestyle() == "--"
    ]


@pytest.mark.matplotlib
@pytest.mark.parametrize("name", [None, "A", "B", "C"])
def test_plot_simultaneous_vertical(name, close_figures):
    res = MultiComparison(Y3, G3).tukeyhsd()
    fig = res.plot_simultaneous(comparison_name=name, xlabel="mean", ylabel="group")
    fig_v = res.plot_simultaneous(
        comparison_name=name, xlabel="group", ylabel="mean", vertical=True
    )
    ax, ax_v = fig.axes[0], fig_v.axes[0]
    # the vertical plot is the horizontal one with the axes swapped
    bars, bars_v = _errorbars(ax), _errorbars(ax_v, vertical=True)
    assert_equal(len(bars_v), len(bars))
    for (pos, values, hw, color), (pos_v, values_v, hw_v, color_v) in zip(
        bars, bars_v, strict=True
    ):
        assert_allclose(pos_v, pos)
        assert_allclose(values_v, values)
        assert_allclose(hw_v, hw)
        assert_equal(color_v, color)
    assert_equal(len(_dashed(ax_v)), 0 if name is None else 2)
    for (x, y), (x_v, y_v) in zip(_dashed(ax), _dashed(ax_v), strict=True):
        assert_allclose(x_v, y)
        assert_allclose(y_v, x)
    assert_allclose(ax_v.get_xlim(), ax.get_ylim())
    assert_allclose(ax_v.get_ylim(), ax.get_xlim())
    assert_allclose(ax_v.get_xlim(), [-1, 3])
    labels = [t.get_text() for t in ax_v.get_xticklabels()]
    assert_equal(labels, ["", "A", "B", "C", ""])
    assert_equal((ax_v.get_xlabel(), ax_v.get_ylabel()), ("group", "mean"))
    if name is None:
        ((pos_v, values_v, hw_v, _),) = bars_v
        assert_allclose(pos_v, [0, 1, 2])
        assert_allclose(values_v, MEANS3_R, rtol=1e-12)
        assert_allclose(hw_v, QCRIT3_R * np.sqrt(MSE3_R / 6) / 2, rtol=1e-7)


@pytest.mark.matplotlib
@pytest.mark.parametrize("vertical", [False, True])
def test_plot_simultaneous_comparison_name_zero(vertical, close_figures):
    # a group labelled 0 is compared with the others, as any other label
    from matplotlib.colors import to_rgba

    res = MultiComparison(Y3, np.repeat([0, 1, 2], 6)).tukeyhsd()
    fig = res.plot_simultaneous(comparison_name=0, vertical=vertical)
    ax = fig.axes[0]
    colors = {}
    for pos, _, _, color in _errorbars(ax, vertical):
        for p in pos:
            colors[int(p)] = to_rgba(color)
    # as for "A" in test_plot_simultaneous_comparison_name
    assert_equal(colors, {0: to_rgba("b"), 1: to_rgba("0.5"), 2: to_rgba("r")})
    assert_equal(len(_dashed(ax)), 2)


def test_tukeyhsd():
    # example multicomp in R p 83

    res = """\
    pair      diff        lwr        upr       p adj
    P-M   8.150000 -10.037586 26.3375861 0.670063958
    S-M  -3.258333 -21.445919 14.9292527 0.982419709
    T-M  23.808333   5.620747 41.9959194 0.006783701
    V-M   4.791667 -13.395919 22.9792527 0.931020848
    S-P -11.408333 -29.595919  6.7792527 0.360680099
    T-P  15.658333  -2.529253 33.8459194 0.113221634
    V-P  -3.358333 -21.545919 14.8292527 0.980350080
    T-S  27.066667   8.879081 45.2542527 0.002027122
    V-S   8.050000 -10.137586 26.2375861 0.679824487
    V-T -19.016667 -37.204253 -0.8290806 0.037710044
    """

    res = np.array([
        [8.150000,  -10.037586, 26.3375861, 0.670063958],
        [-3.258333,  -21.445919, 14.9292527, 0.982419709],
        [23.808333,    5.620747, 41.9959194, 0.006783701],
        [4.791667,  -13.395919, 22.9792527, 0.931020848],
        [-11.408333, -29.595919,  6.7792527, 0.360680099],
        [15.658333,  -2.529253,  33.8459194, 0.113221634],
        [-3.358333, -21.545919,  14.8292527, 0.980350080],
        [27.066667,   8.879081,  45.2542527, 0.002027122],
        [8.050000, -10.137586,  26.2375861, 0.679824487],
        [-19.016667, -37.204253, -0.8290806, 0.037710044]])

    m_r = [94.39167, 102.54167,  91.13333, 118.20000,  99.18333]
    myres = tukeyhsd(m_r, 6, 110.8254416667, alpha=0.05, df=4)
    pairs, reject, meandiffs, std_pairs, confint, q_crit = myres[:6]
    assert_almost_equal(meandiffs, res[:, 0], decimal=5)
    assert_almost_equal(confint, res[:, 1:3], decimal=2)
    assert_equal(reject, res[:, 3] < 0.05)

    # check p-values (divergence of high values is expected)
    small_pvals_idx = [2, 5, 7, 9]
    assert_allclose(myres[8][small_pvals_idx], res[small_pvals_idx, 3], rtol=1e-5)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_tukeyhsd_small_integer_means(dtype):
    # the differences of small integer means wrapped around
    means = np.array([10, 100, 50], dtype=dtype)
    if dtype is np.int8:
        means[0] = -100
    res = tukeyhsd(means, 10, 400.0)
    expected = tukeyhsd(means.astype(float), 10, 400.0)
    first = float(means[0])
    assert_allclose(res[2], [100 - first, 50 - first, -50], rtol=1e-15)
    assert_allclose(res[4], expected[4], rtol=1e-14)
    assert_equal(res[1], expected[1])


@pytest.mark.parametrize("alpha", [-0.05, 5, np.nan])
def test_tukeyhsd_function_alpha_out_of_range(alpha):
    # the critical value was nan and no pair was rejected
    with pytest.raises(ValueError, match="alpha must be in the range"):
        tukeyhsd([1.0, 2.0, 3.0], 10, 1.0, alpha=alpha)


@pytest.fixture(scope="module")
def unbalanced_stats():
    # unequal sample sizes and variances
    rng = np.random.default_rng(4570)
    nobs = [8, 15, 11, 20]
    groups = np.repeat(["a", "b", "c", "d"], nobs)
    endog = rng.normal(np.repeat([1, 1.5, 3, 2], nobs), np.repeat([1, 2, 1, 0.5], nobs))
    table = pd.Series(endog).groupby(groups).agg(["mean", "var", "count"])
    return endog, groups, table


@pytest.mark.parametrize("use_var", ["equal", "unequal"])
def test_tukeyhsd_from_stats(unbalanced_stats, use_var):
    # GH 4570, same results as with the data
    endog, groups, table = unbalanced_stats
    res1 = pairwise_tukeyhsd_from_stats(
        table["mean"], table["var"], table["count"], alpha=0.1, use_var=use_var
    )
    res2 = pairwise_tukeyhsd(endog, groups, alpha=0.1, use_var=use_var)
    assert isinstance(res1, TukeyHSDResults)
    for name in ["meandiffs", "std_pairs", "confint", "pvalues", "q_crit", "df_total"]:
        assert_allclose(getattr(res1, name), getattr(res2, name), rtol=1e-9)
    assert_allclose(res1.variance, res2.variance, rtol=1e-12)
    assert_equal(res1.reject, res2.reject)
    assert 0 < res1.reject.sum() < 6
    assert res1.alpha == 0.1
    assert res1.df_total_hsd == res2.df_total_hsd
    assert str(res1.summary()) == str(res2.summary())
    pd.testing.assert_frame_equal(res1.summary_frame(), res2.summary_frame())
    assert res1.data is None
    assert res1.groups is None


def test_tukeyhsd_from_stats_r():
    # the R results of TestTuckeyHSD2s, TukeyHSD of an unbalanced sample
    data = pd.DataFrame(dta2[3:29])
    table = data.groupby("Treatment")["StressReduction"].agg(["mean", "var", "count"])
    res = pairwise_tukeyhsd_from_stats(
        table["mean"], table["var"], table["count"], alpha=0.01
    )
    assert_allclose(res.pvalues, [0.002837638, 0.150456, 0.1266072], rtol=1e-4)
    confint = [[0.2658549, 3.511923], [-0.5908785, 2.368656], [-2.587133, 0.5871331]]
    assert_allclose(res.confint, confint, rtol=1e-4)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("use_var", ["equal", "unequal"])
def test_tukeyhsd_from_stats_plot(close_figures, unbalanced_stats, use_var):
    endog, groups, table = unbalanced_stats
    res1 = pairwise_tukeyhsd_from_stats(
        table["mean"], table["var"], table["count"], use_var=use_var
    )
    res2 = pairwise_tukeyhsd(endog, groups, use_var=use_var)
    fig = res1.plot_simultaneous(comparison_name="c")
    res2.plot_simultaneous()
    assert_allclose(res1.halfwidths, res2.halfwidths, rtol=1e-9)
    labels = [label.get_text() for label in fig.axes[0].get_yticklabels()]
    assert labels == ["", "a", "b", "c", "d", ""]


def test_tukeyhsd_from_stats_inputs():
    means, variances = [3, 1, 2], [1.5, 1, 2]
    res = pairwise_tukeyhsd_from_stats(means, variances, 10)
    # the order of the groups is kept
    assert_equal(res.groupsunique, [0, 1, 2])
    assert_allclose(res.meandiffs, [-2, -1, 1])
    assert_allclose(res.variance, 1.5)
    res2 = pairwise_tukeyhsd_from_stats(
        means, variances, [10] * 3, group_names=["x", "b", "a"]
    )
    assert_allclose(res2.pvalues, res.pvalues)
    assert res2.summary_frame()["group_c"].tolist() == ["x", "x", "b"]

    # pandas inputs are matched by label
    index = ["x", "b", "a"]
    res3 = pairwise_tukeyhsd_from_stats(
        pd.Series(means, index=index),
        pd.Series(variances, index=index)[::-1],
        pd.Series([5, 10, 15], index=index).sort_index(),
        use_var="unequal",
    )
    res4 = pairwise_tukeyhsd_from_stats(
        means, variances, [5, 10, 15], use_var="unequal"
    )
    assert res3.groupsunique.tolist() == index
    assert_allclose(res3.pvalues, res4.pvalues)


@pytest.mark.parametrize(
    "kwds, match",
    [
        ({"means": [1], "variances": [1], "nobs": 5}, "2 or more groups"),
        ({"means": [1, np.nan, 2]}, "means must be finite"),
        ({"variances": [1, -1, 2]}, "variances must be non-negative"),
        ({"variances": [1, np.nan, 2]}, "variances must be non-negative"),
        ({"variances": [1, 2]}, "variances"),
        ({"nobs": [5, 5]}, "nobs"),
        ({"nobs": [5, 1, 5]}, "nobs must be at least 2"),
        ({"nobs": [5, np.inf, 5]}, "nobs must be at least 2"),
        ({"group_names": ["a", "b"]}, "one name for each of the 3 groups"),
        ({"group_names": ["a", "b", "a"]}, "group_names must be unique"),
        ({"alpha": 1}, "alpha must be in the range"),
        ({"use_var": "pooled"}, "use_var"),
    ],
)
def test_tukeyhsd_from_stats_invalid(kwds, match):
    kwds = {"means": [1, 2, 3], "variances": [1, 1, 1], "nobs": 5, **kwds}
    with pytest.raises(ValueError, match=match):
        pairwise_tukeyhsd_from_stats(**kwds)


@pytest.mark.parametrize("alpha", [0, 1])
def test_tukeyhsd_alpha_end_points_warn(alpha):
    rng = np.random.default_rng(5)
    endog = rng.standard_normal(30) + np.repeat([0.0, 1.0, 0.2], 10)
    groups = np.repeat(["a", "b", "c"], 10)
    expected = pairwise_tukeyhsd(endog, groups)
    with pytest.warns(FutureWarning, match="will raise a ValueError"):
        res = pairwise_tukeyhsd(endog, groups, alpha=alpha)
    assert_allclose(res.meandiffs, expected.meandiffs)
    assert_allclose(res.pvalues, expected.pvalues)
    if alpha == 0:
        # the 100% intervals are the real line and nothing is rejected
        assert_equal(res.confint, np.tile([-np.inf, np.inf], (3, 1)))
        assert not res.reject.any()
    else:
        assert_allclose(res.confint, np.column_stack([res.meandiffs] * 2))
        assert res.reject.all()


def test_tukeyhsd_alpha_zero_constant_groups_raises():
    # the intervals would be nan
    endog = np.repeat([0.0, 1.0, 2.0], 10)
    groups = np.repeat(["a", "b", "c"], 10)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        pairwise_tukeyhsd(endog, groups, alpha=0)


def _bincount_test(x1, x2):
    table = [np.bincount(x1, minlength=3), np.bincount(x2, minlength=3)]
    res = stats.chi2_contingency(table)
    return res[0], res[1]


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.intp])
def test_allpairtest_integer_testfunc_warns(dtype):
    rng = np.random.default_rng(7)
    codes = rng.integers(0, 3, 90).astype(dtype)
    groups = np.repeat(["a", "b", "c"], 30)
    mc = MultiComparison(codes, groups)
    with pytest.warns(FutureWarning, match="needs integer data"):
        res = mc.allpairtest(_bincount_test)[1]
    expected = [
        _bincount_test(codes[groups == i], codes[groups == j])
        for i, j in [("a", "b"), ("a", "c"), ("b", "c")]
    ]
    assert_allclose(res[0], expected)


def test_allpairtest_integer_testfunc_group_order():
    rng = np.random.default_rng(7)
    codes = rng.integers(0, 3, 90)
    groups = np.repeat(["a", "b", "c"], 30)
    with pytest.warns(ValueWarning, match="dropping observations"):
        mc = MultiComparison(codes, groups, group_order=["c", "a"])
    with pytest.warns(FutureWarning, match="needs integer data"):
        res = mc.allpairtest(_bincount_test)[1]
    expected = _bincount_test(codes[groups == "c"], codes[groups == "a"])
    assert_allclose(res[0][0], expected)


def test_allpairtest_float_data_testfunc_error():
    # float data are not converted to integers
    rng = np.random.default_rng(7)
    codes = rng.integers(0, 3, 30).astype(float)
    mc = MultiComparison(codes, np.repeat(["a", "b", "c"], 10))
    with pytest.raises(TypeError):
        mc.allpairtest(_bincount_test)
