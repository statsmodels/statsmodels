from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from pandas import read_csv
import pytest
from scipy import stats

from statsmodels.datasets import anes96
from statsmodels.formula.api import gls, glsar, ols, wls
from statsmodels.stats.anova import anova_lm
from statsmodels.tools.sm_exceptions import SingularMatrixWarning

kidney_table = StringIO("""Days      Duration Weight ID
    0.0      1      1      1
    2.0      1      1      2
    1.0      1      1      3
    3.0      1      1      4
    0.0      1      1      5
    2.0      1      1      6
    0.0      1      1      7
    5.0      1      1      8
    6.0      1      1      9
    8.0      1      1     10
    2.0      1      2      1
    4.0      1      2      2
    7.0      1      2      3
   12.0      1      2      4
   15.0      1      2      5
    4.0      1      2      6
    3.0      1      2      7
    1.0      1      2      8
    5.0      1      2      9
   20.0      1      2     10
   15.0      1      3      1
   10.0      1      3      2
    8.0      1      3      3
    5.0      1      3      4
   25.0      1      3      5
   16.0      1      3      6
    7.0      1      3      7
   30.0      1      3      8
    3.0      1      3      9
   27.0      1      3     10
    0.0      2      1      1
    1.0      2      1      2
    1.0      2      1      3
    0.0      2      1      4
    4.0      2      1      5
    2.0      2      1      6
    7.0      2      1      7
    4.0      2      1      8
    0.0      2      1      9
    3.0      2      1     10
    5.0      2      2      1
    3.0      2      2      2
    2.0      2      2      3
    0.0      2      2      4
    1.0      2      2      5
    1.0      2      2      6
    3.0      2      2      7
    6.0      2      2      8
    7.0      2      2      9
    9.0      2      2     10
   10.0      2      3      1
    8.0      2      3      2
   12.0      2      3      3
    3.0      2      3      4
    7.0      2      3      5
   15.0      2      3      6
    4.0      2      3      7
    9.0      2      3      8
    6.0      2      3      9
    1.0      2      3     10
""")

kidney_table.seek(0)
kidney_table = read_csv(kidney_table, sep=r"\s+", engine="python").astype(int)


class TestAnovaLM:
    @classmethod
    def setup_class(cls):
        # kidney data taken from JT's course
        # do not know the license

        cls.data = kidney_table
        cls.kidney_lm = ols(
            "np.log(Days+1) ~ C(Duration) * C(Weight)", data=cls.data
        ).fit()

    def test_results(self):
        Df = np.array([1, 2, 2, 54])
        sum_sq = np.array([2.339693, 16.97129, 0.6356584, 28.9892])
        # mean_sq = np.array([2.339693, 8.485645, 0.3178292, 0.536837])
        f_value = np.array([4.358293, 15.80674, 0.5920404, np.nan])
        pr_f = np.array([0.0415617, 3.944502e-06, 0.5567479, np.nan])

        results = anova_lm(self.kidney_lm)
        np.testing.assert_equal(results["df"].values, Df)
        np.testing.assert_almost_equal(results["sum_sq"].values, sum_sq, 4)
        np.testing.assert_almost_equal(results["F"].values, f_value, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, pr_f)


class TestAnovaLMNoconstant:
    @classmethod
    def setup_class(cls):
        # kidney data taken from JT's course
        # do not know the license

        cls.data = kidney_table
        cls.kidney_lm = ols(
            "np.log(Days+1) ~ C(Duration) * C(Weight) - 1", data=cls.data
        ).fit()

    def test_results(self):
        Df = np.array([2, 2, 2, 54])
        sum_sq = np.array([158.6415227, 16.97129, 0.6356584, 28.9892])
        # mean_sq = np.array([79.3207613, 8.485645, 0.3178292, 0.536837])
        f_value = np.array([147.7557648, 15.80674, 0.5920404, np.nan])
        pr_f = np.array([1.262324e-22, 3.944502e-06, 0.5567479, np.nan])

        results = anova_lm(self.kidney_lm)
        np.testing.assert_equal(results["df"].values, Df)
        np.testing.assert_almost_equal(results["sum_sq"].values, sum_sq, 4)
        np.testing.assert_almost_equal(results["F"].values, f_value, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, pr_f)

        # > sum2.lm = lm(logDays ~ Duration * Weight - 1, contrasts=list(Duration=contr.sum, Weight=contr.sum))
        # > anova.lm.sum2 <- anova(sum2.lm)
        # > anova.lm.sum2
        # Analysis of Variance Table
        #
        # Response: logDays
        #                 Df  Sum Sq Mean Sq F value    Pr(>F)
        # Duration         2 158.642  79.321 147.756 < 2.2e-16 ***
        # Weight           2  16.971   8.486  15.807 3.945e-06 ***
        # Duration:Weight  2   0.636   0.318   0.592    0.5567
        # Residuals       54  28.989   0.537
        # ---
        # Signif. codes:  0`***` 0.001`**` 0.01`*` 0.05`.` 0.1` ` 1


class TestAnovaLMCompare(TestAnovaLM):
    def test_results(self):
        new_model = ols("np.log(Days+1) ~ C(Duration) + C(Weight)", self.data).fit()
        results = anova_lm(new_model, self.kidney_lm)

        Res_Df = np.array([56, 54])
        RSS = np.array([29.62486, 28.9892])
        Df = np.array([0, 2])
        Sum_of_Sq = np.array([np.nan, 0.6356584])
        F = np.array([np.nan, 0.5920404])
        PrF = np.array([np.nan, 0.5567479])

        np.testing.assert_equal(results["df_resid"].values, Res_Df)
        np.testing.assert_almost_equal(results["ssr"].values, RSS, 4)
        np.testing.assert_almost_equal(results["df_diff"].values, Df)
        np.testing.assert_almost_equal(results["ss_diff"].values, Sum_of_Sq)
        np.testing.assert_almost_equal(results["F"].values, F)
        np.testing.assert_almost_equal(results["Pr(>F)"].values, PrF)


class TestAnovaLMCompareNoconstant(TestAnovaLM):
    def test_results(self):
        new_model = ols("np.log(Days+1) ~ C(Duration) + C(Weight) - 1", self.data).fit()
        results = anova_lm(new_model, self.kidney_lm)

        Res_Df = np.array([56, 54])
        RSS = np.array([29.62486, 28.9892])
        Df = np.array([0, 2])
        Sum_of_Sq = np.array([np.nan, 0.6356584])
        F = np.array([np.nan, 0.5920404])
        PrF = np.array([np.nan, 0.5567479])

        np.testing.assert_equal(results["df_resid"].values, Res_Df)
        np.testing.assert_almost_equal(results["ssr"].values, RSS, 4)
        np.testing.assert_almost_equal(results["df_diff"].values, Df)
        np.testing.assert_almost_equal(results["ss_diff"].values, Sum_of_Sq)
        np.testing.assert_almost_equal(results["F"].values, F)
        np.testing.assert_almost_equal(results["Pr(>F)"].values, PrF)


@pytest.mark.parametrize(
    "scale, f_value, pr_f",
    [
        (
            None,
            [15.806744782436626, 0.592040439588771],
            [3.94450163999480e-06, 0.556747851461671],
        ),
        (
            0.5,
            [16.971290865453263, 0.635658425733308],
            [1.91096536882875e-06, 0.533502666953672],
        ),
    ],
)
def test_anova_lm_compare_three_models(scale, f_value, pr_f):
    # The p-values of all rows use the residual degrees of freedom of the
    # largest model, whose scale is the denominator of the F statistics.
    # The second row used its own residual degrees of freedom, 56 instead
    # of 54. R 4.6.2, kidney data with Duration and Weight as factors:
    # m1 <- lm(log(Days + 1) ~ Duration, data = d)
    # m2 <- lm(log(Days + 1) ~ Duration + Weight, data = d)
    # m3 <- lm(log(Days + 1) ~ Duration * Weight, data = d)
    # anova(m1, m2, m3); anova(m1, m2, m3, scale = 0.5)
    formulas = [
        "np.log(Days+1) ~ C(Duration)",
        "np.log(Days+1) ~ C(Duration) + C(Weight)",
        "np.log(Days+1) ~ C(Duration) * C(Weight)",
    ]
    models = [ols(f, kidney_table).fit() for f in formulas]
    table = anova_lm(*models, scale=scale)
    np.testing.assert_equal(table["df_resid"].values, [58, 56, 54])
    np.testing.assert_allclose(table["F"].values[1:], f_value, rtol=1e-10)
    np.testing.assert_allclose(table["Pr(>F)"].values[1:], pr_f, rtol=1e-10)
    assert np.isnan(table["Pr(>F)"].iloc[0])


class TestAnova2(TestAnovaLM):
    # drop some observations to make an unbalanced, disproportionate panel
    # to make sure things are okay

    def test_results(self):
        data = self.data.drop([0, 1, 2])
        anova_ii = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", data).fit()

        Sum_Sq = np.array([3.067066, 13.27205, 0.1905093, 27.60181])
        Df = np.array([1, 2, 2, 51])
        F_value = np.array([5.667033, 12.26141, 0.1760025, np.nan])
        PrF = np.array([0.02106078, 4.487909e-05, 0.8391231, np.nan])

        results = anova_lm(anova_ii, typ="II")
        np.testing.assert_equal(results["df"].values, Df)
        np.testing.assert_almost_equal(results["sum_sq"].values, Sum_Sq, 4)
        np.testing.assert_almost_equal(results["F"].values, F_value, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, PrF)


class TestAnova2Noconstant(TestAnovaLM):
    # drop some observations to make an unbalanced, disproportionate panel
    # to make sure things are okay

    def test_results(self):
        data = self.data.drop([0, 1, 2])
        anova_ii = ols(
            "np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum) - 1", data
        ).fit()

        Sum_Sq = np.array([154.7131692, 13.27205, 0.1905093, 27.60181])
        Df = np.array([2, 2, 2, 51])
        F_value = np.array([142.9321191, 12.26141, 0.1760025, np.nan])
        PrF = np.array([1.238624e-21, 4.487909e-05, 0.8391231, np.nan])

        results = anova_lm(anova_ii, typ="II")
        np.testing.assert_equal(results["df"].values, Df)
        np.testing.assert_almost_equal(results["sum_sq"].values, Sum_Sq, 4)
        np.testing.assert_almost_equal(results["F"].values, F_value, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, PrF)

        # > sum2.lm.dropped <- lm(logDays ~ Duration * Weight - 1,  dta.dropped,
        #                 contrasts=list(Duration=contr.sum, Weight=contr.sum))
        # > anova.ii.dropped2 <- Anova(sum2.lm.dropped, type='II')
        # > anova.ii.dropped2
        # Anova Table (Type II tests)
        #
        # Response: logDays
        #                  Sum Sq Df F value    Pr(>F)
        # Duration        154.713  2 142.932 < 2.2e-16 ***
        # Weight           13.272  2  12.261 4.488e-05 ***
        # Duration:Weight   0.191  2   0.176    0.8391
        # Residuals        27.602 51


class TestAnova2HC0(TestAnovaLM):
    # NOTE: R does not return SSq with robust covariance. Why?
    # drop some observations to make an unbalanced, disproportionate panel
    # to make sure things are okay

    def test_results(self):
        data = self.data.drop([0, 1, 2])
        anova_ii = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", data).fit()

        # Sum_Sq = np.array([
        #      151.4065, 2.904723, 13.45718, 0.1905093, 27.60181
        #     ])

        Df = np.array([1, 2, 2, 51])
        F = np.array([6.972744, 13.7804, 0.1709936, np.nan])
        PrF = np.array([0.01095599, 1.641682e-05, 0.8433081, np.nan])

        results = anova_lm(anova_ii, typ="II", robust="hc0")
        np.testing.assert_equal(results["df"].values, Df)
        # np.testing.assert_almost_equal(results['sum_sq'].values, Sum_Sq, 4)

        np.testing.assert_almost_equal(results["F"].values, F, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, PrF)


class TestAnova2HC1(TestAnovaLM):
    # drop some observations to make an unbalanced, disproportionate panel
    # to make sure things are okay

    def test_results(self):
        data = self.data.drop([0, 1, 2])
        anova_ii = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", data).fit()

        # Sum_Sq = np.array([
        #      151.4065, 2.904723, 13.45718, 0.1905093, 27.60181
        #     ])

        Df = np.array([1, 2, 2, 51])
        F = np.array([6.238771, 12.32983, 0.1529943, np.nan])
        PrF = np.array([0.01576555, 4.285456e-05, 0.858527, np.nan])

        results = anova_lm(anova_ii, typ="II", robust="hc1")
        np.testing.assert_equal(results["df"].values, Df)
        # np.testing.assert_almost_equal(results['sum_sq'].values, Sum_Sq, 4)

        np.testing.assert_almost_equal(results["F"].values, F, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, PrF)


class TestAnova2HC2(TestAnovaLM):
    # drop some observations to make an unbalanced, disproportionate panel
    # to make sure things are okay

    def test_results(self):
        data = self.data.drop([0, 1, 2])
        anova_ii = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", data).fit()

        # Sum_Sq = np.array([
        #      151.4065, 2.904723, 13.45718, 0.1905093, 27.60181
        #     ])

        Df = np.array([1, 2, 2, 51])
        F = np.array([6.267499, 12.25354, 0.1501224, np.nan])
        PrF = np.array([0.01554009, 4.511826e-05, 0.8609815, np.nan])

        results = anova_lm(anova_ii, typ="II", robust="hc2")
        np.testing.assert_equal(results["df"].values, Df)
        # np.testing.assert_almost_equal(results['sum_sq'].values, Sum_Sq, 4)

        np.testing.assert_almost_equal(results["F"].values, F, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, PrF)


class TestAnova2HC3(TestAnovaLM):
    # drop some observations to make an unbalanced, disproportionate panel
    # to make sure things are okay

    def test_results(self):
        data = self.data.drop([0, 1, 2])
        anova_ii = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", data).fit()

        # Sum_Sq = np.array([
        #      151.4065, 2.904723, 13.45718, 0.1905093, 27.60181
        #     ])

        Df = np.array([1, 2, 2, 51])
        F = np.array([5.633786, 10.89842, 0.1317223, np.nan])
        PrF = np.array([0.02142223, 0.0001145965, 0.8768817, np.nan])

        results = anova_lm(anova_ii, typ="II", robust="hc3")
        np.testing.assert_equal(results["df"].values, Df)
        # np.testing.assert_almost_equal(results['sum_sq'].values, Sum_Sq, 4)

        np.testing.assert_almost_equal(results["F"].values, F, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, PrF)

        # robust is not case sensitive
        results_upper = anova_lm(anova_ii, typ="II", robust="HC3")
        np.testing.assert_almost_equal(results_upper["F"].values, F, 4)


@pytest.mark.parametrize("robust", ["hc0", "hc3", "HC1"])
@pytest.mark.parametrize("typ", [1, "I"])
def test_anova_lm_robust_type1_raises(robust, typ):
    # Type I tables and model comparisons do not use a robust covariance;
    # robust was ignored for them
    small = ols("np.log(Days+1) ~ C(Duration) + C(Weight)", kidney_table).fit()
    large = ols("np.log(Days+1) ~ C(Duration) * C(Weight)", kidney_table).fit()
    match = "robust is not available for Type I tables"
    with pytest.raises(NotImplementedError, match=match):
        anova_lm(large, typ=typ, robust=robust)
    with pytest.raises(NotImplementedError, match=match):
        anova_lm(small, large, typ=typ, robust=robust)
    # robust=None is the Type I table and the comparison of TestAnovaLM and
    # TestAnovaLMCompare (R values)
    table = anova_lm(large, typ=typ, robust=None)
    np.testing.assert_almost_equal(
        table["F"].values, [4.358293, 15.80674, 0.5920404, np.nan], 4
    )
    table = anova_lm(small, large, typ=typ, robust=None)
    np.testing.assert_almost_equal(table["F"].values, [np.nan, 0.5920404])


@pytest.mark.parametrize("robust", ["hc4", "HAC", ""])
@pytest.mark.parametrize("typ", [1, 2, 3])
def test_anova_lm_robust_invalid(robust, typ):
    # Type I tables ignored any value
    small = ols("np.log(Days+1) ~ C(Duration) + C(Weight)", kidney_table).fit()
    large = ols("np.log(Days+1) ~ C(Duration) * C(Weight)", kidney_table).fit()
    match = r"robust must be one of: 'hc0', 'hc1', 'hc2', 'hc3'"
    with pytest.raises(ValueError, match=match):
        anova_lm(large, typ=typ, robust=robust)
    with pytest.raises(ValueError, match=match):
        anova_lm(small, large, robust=robust)


@pytest.mark.parametrize(
    "robust, typ",
    [
        (True, 1),
        (3, 1),
        (0, "I"),
        (True, 2),
        (3, 2),
        (False, 2),
        (False, 3),
        (False, "III"),
    ],
)
def test_anova_lm_robust_not_string(robust, typ):
    # A value that is not a string raised ValueError, or AttributeError in
    # earlier versions, except robust=False in Type I tables
    small = ols("np.log(Days+1) ~ C(Duration) + C(Weight)", kidney_table).fit()
    large = ols("np.log(Days+1) ~ C(Duration) * C(Weight)", kidney_table).fit()
    match = "robust must be a string or None"
    with pytest.raises(TypeError, match=match):
        anova_lm(large, typ=typ, robust=robust)
    if robust is not False:
        with pytest.raises(TypeError, match=match):
            anova_lm(small, large, robust=robust)


@pytest.mark.parametrize("robust", [False, np.False_])
@pytest.mark.parametrize("typ", [1, "I"])
def test_anova_lm_robust_false_type1(robust, typ):
    # Type I tables and model comparisons ignored robust, so robust=False
    # gave the table without a robust covariance. It is deprecated and
    # treated as None. The tables of TestAnovaLM and TestAnovaLMCompare (R
    # values).
    small = ols("np.log(Days+1) ~ C(Duration) + C(Weight)", kidney_table).fit()
    large = ols("np.log(Days+1) ~ C(Duration) * C(Weight)", kidney_table).fit()
    match = "robust=False is deprecated for Type I tables and model comparisons"
    with pytest.warns(FutureWarning, match=match) as record:
        table = anova_lm(large, typ=typ, robust=robust)
    # the warning points at the caller of anova_lm
    assert record[0].filename == __file__
    np.testing.assert_allclose(
        table["F"].values, [4.358293, 15.80674, 0.5920404, np.nan], rtol=1e-6
    )
    np.testing.assert_allclose(
        table["sum_sq"].values, [2.339693, 16.97129, 0.6356584, 28.9892], rtol=1e-6
    )
    with pytest.warns(FutureWarning, match=match) as record:
        table = anova_lm(small, large, typ=typ, robust=robust)
    assert record[0].filename == __file__
    np.testing.assert_allclose(table["F"].values, [np.nan, 0.5920404], rtol=1e-6)
    np.testing.assert_allclose(table["Pr(>F)"].values, [np.nan, 0.5567479], rtol=1e-6)


@pytest.mark.parametrize("robust", ["nonrobust", "NonRobust"])
def test_anova_lm_robust_nonrobust_type1(robust):
    # the non-robust table is what "nonrobust" asks for
    small = ols("np.log(Days+1) ~ C(Duration) + C(Weight)", kidney_table).fit()
    large = ols("np.log(Days+1) ~ C(Duration) * C(Weight)", kidney_table).fit()
    match = "will raise a ValueError in statsmodels 0.18"
    with pytest.warns(FutureWarning, match=match) as record:
        table = anova_lm(large, robust=robust)
    assert record[0].filename == __file__
    pd.testing.assert_frame_equal(table, anova_lm(large))
    with pytest.warns(FutureWarning, match=match):
        table = anova_lm(small, large, robust=robust)
    pd.testing.assert_frame_equal(table, anova_lm(small, large))


@pytest.mark.parametrize("typ", [2, 3])
def test_anova_lm_robust_nonrobust_typ23_raises(typ):
    res = ols("np.log(Days+1) ~ C(Duration) * C(Weight)", kidney_table).fit()
    with pytest.raises(ValueError, match="robust must be one of"):
        anova_lm(res, typ=typ, robust="nonrobust")


class TestAnova3(TestAnovaLM):
    # drop some observations to make an unbalanced, disproportionate panel
    # to make sure things are okay

    def test_results(self):
        data = self.data.drop([0, 1, 2])
        anova_iii = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", data).fit()

        Sum_Sq = np.array([151.4065, 2.904723, 13.45718, 0.1905093, 27.60181])
        Df = np.array([1, 1, 2, 2, 51])
        F_value = np.array([279.7545, 5.367071, 12.43245, 0.1760025, np.nan])
        PrF = np.array([2.379855e-22, 0.02457384, 3.999431e-05, 0.8391231, np.nan])

        results = anova_lm(anova_iii, typ="III")
        np.testing.assert_equal(results["df"].values, Df)
        np.testing.assert_almost_equal(results["sum_sq"].values, Sum_Sq, 4)
        np.testing.assert_almost_equal(results["F"].values, F_value, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, PrF)


class TestAnova3HC0(TestAnovaLM):
    # NOTE: R does not return SSq with robust covariance. Why?
    # drop some observations to make an unbalanced, disproportionate panel
    # to make sure things are okay

    def test_results(self):
        data = self.data.drop([0, 1, 2])
        anova_iii = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", data).fit()

        # Sum_Sq = np.array([
        #      151.4065, 2.904723, 13.45718, 0.1905093, 27.60181
        #     ])

        Df = np.array([1, 1, 2, 2, 51])
        F = np.array([298.3404, 5.723638, 13.76069, 0.1709936, np.nan])
        PrF = np.array([5.876255e-23, 0.02046031, 1.662826e-05, 0.8433081, np.nan])

        results = anova_lm(anova_iii, typ="III", robust="hc0")
        np.testing.assert_equal(results["df"].values, Df)
        # np.testing.assert_almost_equal(results['sum_sq'].values, Sum_Sq, 4)

        np.testing.assert_almost_equal(results["F"].values, F, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, PrF)


class TestAnova3HC1(TestAnovaLM):
    # drop some observations to make an unbalanced, disproportionate panel
    # to make sure things are okay

    def test_results(self):
        data = self.data.drop([0, 1, 2])
        anova_iii = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", data).fit()

        # Sum_Sq = np.array([
        #      151.4065, 2.904723, 13.45718, 0.1905093, 27.60181
        #     ])

        Df = np.array([1, 1, 2, 2, 51])
        F = np.array([266.9361, 5.12115, 12.3122, 0.1529943, np.nan])
        PrF = np.array([6.54355e-22, 0.02792296, 4.336712e-05, 0.858527, np.nan])

        results = anova_lm(anova_iii, typ="III", robust="hc1")
        np.testing.assert_equal(results["df"].values, Df)
        # np.testing.assert_almost_equal(results['sum_sq'].values, Sum_Sq, 4)

        np.testing.assert_almost_equal(results["F"].values, F, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, PrF)


class TestAnova3HC2(TestAnovaLM):
    # drop some observations to make an unbalanced, disproportionate panel
    # to make sure things are okay

    def test_results(self):
        data = self.data.drop([0, 1, 2])
        anova_iii = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", data).fit()

        # Sum_Sq = np.array([
        #      151.4065, 2.904723, 13.45718, 0.1905093, 27.60181
        #     ])

        Df = np.array([1, 1, 2, 2, 51])
        F = np.array([264.5137, 5.074677, 12.19158, 0.1501224, np.nan])
        PrF = np.array([7.958286e-22, 0.02860926, 4.704831e-05, 0.8609815, np.nan])

        results = anova_lm(anova_iii, typ="III", robust="hc2")
        np.testing.assert_equal(results["df"].values, Df)
        # np.testing.assert_almost_equal(results['sum_sq'].values, Sum_Sq, 4)

        np.testing.assert_almost_equal(results["F"].values, F, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, PrF)


class TestAnova3HC3(TestAnovaLM):
    # drop some observations to make an unbalanced, disproportionate panel
    # to make sure things are okay

    def test_results(self):
        data = self.data.drop([0, 1, 2])
        anova_iii = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", data).fit()

        # Sum_Sq = np.array([
        #      151.4065, 2.904723, 13.45718, 0.1905093, 27.60181
        #     ])

        Df = np.array([1, 1, 2, 2, 51])
        F = np.array([234.4026, 4.496996, 10.79903, 0.1317223, np.nan])
        PrF = np.array([1.037224e-20, 0.03883841, 0.0001228716, 0.8768817, np.nan])

        results = anova_lm(anova_iii, typ="III", robust="hc3")
        np.testing.assert_equal(results["df"].values, Df)
        # np.testing.assert_almost_equal(results['sum_sq'].values, Sum_Sq, 4)

        np.testing.assert_almost_equal(results["F"].values, F, 4)
        np.testing.assert_almost_equal(results["PR(>F)"].values, PrF)


def test_anova_lm_model_order_error():
    # Models passed in decreasing order of complexity should raise,
    # rather than silently producing NaN via negative df_diff.
    rs = np.random.RandomState(42)
    df = pd.DataFrame(
        {
            "y": rs.randn(50),
            "x1": rs.randn(50),
            "x2": rs.randn(50),
        }
    )

    model_small = ols("y ~ x1", data=df).fit()
    model_large = ols("y ~ x1 + x2", data=df).fit()

    error_msg = "Models must be passed in order of increasing complexity"
    with pytest.raises(ValueError, match=error_msg):
        anova_lm(model_large, model_small)


def test_anova_lm_model_order_correct():
    # Correct order should not raise and should produce a real p-value.
    rs = np.random.RandomState(42)
    df = pd.DataFrame(
        {
            "y": rs.randn(50),
            "x1": rs.randn(50),
            "x2": rs.randn(50),
        }
    )

    model_small = ols("y ~ x1", data=df).fit()
    model_large = ols("y ~ x1 + x2", data=df).fit()

    result = anova_lm(model_small, model_large)
    assert not np.isnan(result["Pr(>F)"].iloc[-1])


def test_anova_lm_compare_scale():
    # R 4.6.2, kidney data with Duration and Weight as factors:
    # m2 <- lm(log(Days + 1) ~ Duration + Weight, data = d)
    # m3 <- lm(log(Days + 1) ~ Duration * Weight, data = d)
    # anova(m2, m3, scale = 0.5)
    m2 = ols("np.log(Days+1) ~ C(Duration) + C(Weight)", kidney_table).fit()
    m3 = ols("np.log(Days+1) ~ C(Duration) * C(Weight)", kidney_table).fit()
    table = anova_lm(m2, m3, scale=0.5)
    np.testing.assert_allclose(
        table["ssr"], [29.6248563709286, 28.9891979451953], rtol=1e-10
    )
    np.testing.assert_allclose(table.loc[1, "ss_diff"], 0.635658425733308, rtol=1e-10)
    # F = ss_diff / df_diff / scale
    np.testing.assert_allclose(table.loc[1, "F"], 0.635658425733308, rtol=1e-10)
    np.testing.assert_allclose(table.loc[1, "Pr(>F)"], 5.33502666953672e-01, rtol=1e-10)
    assert np.isnan(table.loc[0, "F"])
    assert np.isnan(table.loc[0, "Pr(>F)"])


def test_anova_lm_invalid_typ():
    res = ols("np.log(Days+1) ~ C(Duration) + C(Weight)", kidney_table).fit()
    for typ in (4, "IV"):
        with pytest.raises(NotImplementedError, match="Type IV not yet implemented"):
            anova_lm(res, typ=typ)
    small = ols("np.log(Days+1) ~ C(Duration)", kidney_table).fit()
    for typ in (2, "II", 3, "III"):
        with pytest.raises(ValueError, match="Multiple models only supported for type I"):
            anova_lm(small, res, typ=typ)


ANOVA_TYPES = [
    (1, "I"),
    ("I", "I"),
    (2, "II"),
    ("II", "II"),
    (3, "III"),
    ("III", "III"),
]


def fit_rank_deficient(model_func, formula, data, **kwargs):
    with pytest.warns(SingularMatrixWarning):
        return model_func(formula, data=data, **kwargs).fit()


def nested_data(label_within):
    # Original 60 observations from GH 8506, not generated substitutes.
    path = Path(__file__).parent / "results" / "anova_nested.csv"
    data = read_csv(path)
    if label_within:
        data["B"] = data["B"].str[-1]
    return data.astype({"A": "category", "B": "category"})


@pytest.mark.parametrize("robust", [None, "hc3"])
@pytest.mark.parametrize("typ, label", ANOVA_TYPES[2:])
@pytest.mark.parametrize("formula", ["y ~ x + duplicate", "y ~ x + zero"])
def test_rank_deficient(formula, typ, label, robust):
    # The duplicate or the zero column would be assigned an arbitrary sum of
    # squares in Type II and III tables because the hypothesis on the
    # redundant column is not testable. Type I tables of OLS models give the
    # redundant term zero degrees of freedom, see test_type1_aliased_term.
    data = pd.DataFrame(
        {
            "y": [0, 1, 0, -1] * 3,
            "x": np.arange(12),
            "duplicate": np.arange(12),
            "zero": np.zeros(12),
        }
    )
    res = fit_rank_deficient(ols, formula, data)
    msg = f"Type {label} ANOVA requires a full-rank design matrix.*3 columns and rank 2"
    with pytest.raises(ValueError, match=msg):
        anova_lm(res, typ=typ, robust=robust)


@pytest.mark.parametrize("typ, label", ANOVA_TYPES[2:])
def test_more_columns_than_observations(typ, label):
    data = pd.DataFrame({"y": [1.0, 2.0, 4.0], "x": [0.0, 1.0, 2.0]})
    res = fit_rank_deficient(ols, "y ~ x + I(x**2) + I(x**3)", data)
    with pytest.raises(ValueError, match=f"Type {label} ANOVA requires a full-rank"):
        anova_lm(res, typ=typ)


@pytest.mark.parametrize("typ, label", ANOVA_TYPES[2:])
@pytest.mark.parametrize("formula", ["y ~ C(a) * C(b)", "y ~ C(a):C(b)"])
def test_empty_cell(formula, typ, label):
    # No observation in the cell (a="u", b="q"), so one interaction column is
    # identically zero. This used to give a negative sum of squares for Type
    # II and too many degrees of freedom for the interaction.
    rng = np.random.default_rng(5398)
    cells = [("u", "p"), ("v", "p"), ("v", "q"), ("w", "p"), ("w", "q")]
    data = pd.DataFrame(
        {
            "a": [a for a, _ in cells for _ in range(4)],
            "b": [b for _, b in cells for _ in range(4)],
            "y": rng.standard_normal(20),
        }
    )
    res = fit_rank_deficient(ols, formula, data)
    with pytest.raises(ValueError, match=f"Type {label} ANOVA requires a full-rank"):
        anova_lm(res, typ=typ)


@pytest.mark.parametrize("typ, label", ANOVA_TYPES[2:])
def test_nested_factor_crossed_with_unique_labels(typ, label):
    # GH 8506. If the labels of B are unique to a level of A, A + A:B contains
    # the interactions of B with the levels of A that do not contain it.
    data = nested_data(label_within=False)
    res = fit_rank_deficient(ols, "y ~ A + A:B", data)
    assert res.model.exog.shape[1] == 36
    with pytest.raises(ValueError, match=f"Type {label} ANOVA requires a full-rank"):
        anova_lm(res, typ=typ)


@pytest.mark.parametrize("typ", [1, 2, 3])
def test_nested_factor_labeled_within(typ):
    # Reusing the labels of B in every level of A gives a full-rank design.
    data = nested_data(label_within=True)
    res = ols("y ~ A/B", data=data).fit()
    table = anova_lm(res, typ=typ)
    assert table.loc["Residual", "df"] == 48
    # The sum of squares of the last term is the same for all types and
    # is the reduction in the residual sum of squares from adding A:B to A.
    ssr_a = ols("y ~ A", data=data).fit().ssr
    ssr_nested = ols("y ~ A + A:B", data=data).fit().ssr
    assert table.loc["A:B", "df"] == 9
    np.testing.assert_allclose(table.loc["A:B", "sum_sq"], ssr_a - ssr_nested)
    if typ in (1, 2):
        # A is not adjusted for A:B
        ssr_const = ols("y ~ 1", data=data).fit().ssr
        assert table.loc["A", "df"] == 2
        np.testing.assert_allclose(table.loc["A", "sum_sq"], ssr_const - ssr_a)


@pytest.mark.parametrize("typ, label", ANOVA_TYPES)
def test_zero_weights_rank_deficient(typ, label):
    # The design matrix has full column rank, but all of the observations of
    # level "u" have zero weight, so the weighted design matrix does not.
    rng = np.random.default_rng(10340)
    data = pd.DataFrame(
        {
            "a": np.repeat(["u", "v", "w"], 8),
            "b": np.tile(["p", "q"], 12),
            "y": rng.standard_normal(24),
        }
    )
    weights = np.where(data["a"] == "u", 0.0, 1.0)
    res = fit_rank_deficient(wls, "y ~ C(a) + C(b)", data, weights=weights)
    assert np.linalg.matrix_rank(res.model.exog) == res.model.exog.shape[1]
    with pytest.raises(ValueError, match=f"Type {label} ANOVA requires a full-rank"):
        anova_lm(res, typ=typ)


@pytest.mark.parametrize("typ", [1, "I", 2, "II", 3, "III"])
@pytest.mark.parametrize("method", ["pinv", "qr"])
def test_full_rank_control(typ, method):
    # Dropping the redundant column leaves the fit unchanged and the table
    # of the model without it is available.
    data = pd.DataFrame(
        {
            "y": [0, 1, 0, -1] * 3,
            "x": np.arange(12),
            "duplicate": np.arange(12),
        }
    )
    res = ols("y ~ x", data=data).fit(method=method)
    table = anova_lm(res, typ=typ)
    pvalue = "PR(>F)"
    np.testing.assert_allclose(table.loc["x", pvalue], res.pvalues["x"])
    np.testing.assert_allclose(table.loc["Residual", "sum_sq"], res.ssr)
    assert table.loc["Residual", "df"] == res.df_resid
    redundant = fit_rank_deficient(ols, "y ~ x + duplicate", data)
    np.testing.assert_allclose(redundant.fittedvalues, res.fittedvalues, atol=1e-12)


@pytest.mark.parametrize("typ", [1, "I"])
@pytest.mark.parametrize("intercept", [True, False])
def test_type1_nested_original(typ, intercept):
    # GH 8506, josef-pkt's full-rank recoding reference:
    # https://github.com/statsmodels/statsmodels/issues/8506#issuecomment-1307746481
    # Independently, these are the between-A and within-A/between-B group
    # mean sums of squares; the observations are retained in results/.
    data = nested_data(label_within=False)
    formula = "y ~ A + A:B" if intercept else "y ~ 0 + A + A:B"
    res = fit_rank_deficient(ols, formula, data)
    table = anova_lm(res, typ=typ)
    expected_ss = [441.2333333333333, 2656.9, 18388.8]
    if not intercept:
        expected_ss[0] += len(data) * data["y"].mean() ** 2
    np.testing.assert_allclose(table["sum_sq"], expected_ss, rtol=1e-12)
    np.testing.assert_array_equal(table["df"], [2 if intercept else 3, 9, 48])
    np.testing.assert_allclose(table.iloc[:2]["F"], table.iloc[:2]["mean_sq"] / 383.1)
    np.testing.assert_allclose(
        table["sum_sq"].sum(),
        np.sum((data.y - data.y.mean()) ** 2) if intercept else data.y @ data.y,
    )
    # R 4.6.2, anova(lm(y ~ A + A:B, data)) and anova(lm(y ~ 0 + A + A:B, data))
    if intercept:
        f_value = [0.575872270077437, 0.770584993764319]
        pvalue = [0.566050545230427, 0.643738422769978]
    else:
        f_value = [2.18071869833812, 0.77058499376432]
        pvalue = [0.102465078197781, 0.643738422769978]
    np.testing.assert_allclose(table["F"].iloc[:2], f_value, rtol=1e-12)
    np.testing.assert_allclose(table["PR(>F)"].iloc[:2], pvalue, rtol=1e-12)


def test_type1_nested_unequal_levels_and_observations():
    # Unequal nested levels cannot be made full rank just by relabeling B.
    data = nested_data(label_within=False)
    data = data.loc[~data.B.isin(["B11", "B12", "B21"])].iloc[2:].copy()
    data["A"] = data.A.cat.remove_unused_categories()
    data["B"] = data.B.cat.remove_unused_categories()
    res = fit_rank_deficient(ols, "y ~ A/B", data)
    table = anova_lm(res)
    mean_a = data.groupby("A", observed=True).y.transform("mean")
    mean_b = data.groupby("B", observed=True).y.transform("mean")
    expected = [
        np.sum((mean_a - data.y.mean()) ** 2),
        np.sum((mean_b - mean_a) ** 2),
        np.sum((data.y - mean_b) ** 2),
    ]
    np.testing.assert_allclose(table["sum_sq"], expected, rtol=1e-12)
    np.testing.assert_array_equal(table["df"], [2, 6, len(data) - 9])
    # R 4.6.2, anova(lm(y ~ A/B, data)) on the same 43 observations
    sum_sq = [513.626162790697, 932.625000000001, 14384.4]
    f_value = [0.607021826940425, 0.367403228497539]
    pvalue = [0.550771321959262, 0.894450140177240]
    np.testing.assert_allclose(table["sum_sq"], sum_sq, rtol=1e-12)
    np.testing.assert_allclose(table["F"].iloc[:2], f_value, rtol=1e-12)
    np.testing.assert_allclose(table["PR(>F)"].iloc[:2], pvalue, rtol=1e-12)


@pytest.mark.parametrize("covariate", ["year", "elevation"])
def test_type1_nested_covariate(covariate):
    # A calendar year next to the intercept makes the fit ill-conditioned,
    # so its residuals are only accurate to about 1e-11 relative. The table
    # is still given; year is orthogonal to the cells of A and B, so the
    # sums of squares of A and A:B are those without it.
    # R 4.6.2, anova(lm(y ~ year + A + A:B, data))
    # The elevation of the plots at the three sites of A is nearly constant
    # within a site and still adds one degree of freedom after A. Its part
    # orthogonal to A is that of year, so the table is the same. R gives it
    # to about 1e-10 for anova(lm(y ~ A + A:B + elevation, data)).
    data = nested_data(label_within=False)
    offset = np.tile(np.arange(5), 12)
    if covariate == "year":
        data["year"] = 2010.0 + offset
        formula = "y ~ year + A + A:B"
    else:
        site = {"A1": 1000.0, "A2": 2000.0, "A3": 3000.0}
        data["elevation"] = data.A.map(site).astype(float) + 0.01 * offset
        formula = "y ~ A + A:B + elevation"
    res = fit_rank_deficient(ols, formula, data)
    table = anova_lm(res)
    terms = [covariate, "A", "A:B"]
    sum_sq = [1606.00833333333, 441.233333333333, 2656.9]
    f_value = [4.49760642722, 0.617834239933, 0.826735056825]
    pvalue = [0.0392474925047, 0.543431205471, 0.594929593228]
    np.testing.assert_allclose(table.loc[terms, "df"], [1, 2, 9])
    # R's values of this ill-conditioned fit differ from each other by about
    # 1e-12 when the terms are reordered, the residual sum of squares of the
    # fit is accurate to about 1e-11
    np.testing.assert_allclose(table.loc[terms, "sum_sq"], sum_sq, rtol=1e-9)
    np.testing.assert_allclose(table.loc[terms, "F"], f_value, rtol=1e-9)
    np.testing.assert_allclose(table.loc[terms, "PR(>F)"], pvalue, rtol=1e-9)
    np.testing.assert_allclose(
        table.loc["Residual", ["df", "sum_sq"]], [47, 16782.7916666667], rtol=1e-9
    )


@pytest.mark.parametrize("redundant", ["duplicate", "zero"])
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("test", ["F", "Chisq"])
def test_type1_aliased_term(redundant, first, test):
    data = nested_data(label_within=False)
    data["x"] = np.arange(len(data))
    data["duplicate"] = data.x
    data["zero"] = 0.0
    terms = f"{redundant} + x" if first else f"x + {redundant}"
    res = fit_rank_deficient(ols, "y ~ " + terms, data)
    table = anova_lm(res, test=test)
    reference = anova_lm(ols("y ~ x", data=data).fit(), test=test)
    alias = "x" if first and redundant == "duplicate" else redundant
    identified = redundant if alias == "x" else "x"
    np.testing.assert_allclose(table.loc[identified], reference.loc["x"], rtol=1e-12)
    np.testing.assert_array_equal(table.loc[alias, ["df", "sum_sq"]], [0, 0])
    assert table.loc[alias, ["mean_sq", test, f"PR(>{test})"]].isna().all()


def test_type1_rank_zero():
    data = nested_data(label_within=False)
    data["zero"] = 0.0
    table = anova_lm(fit_rank_deficient(ols, "y ~ 0 + zero", data))
    np.testing.assert_array_equal(table["df"], [0, len(data)])
    np.testing.assert_allclose(table["sum_sq"], [0, data.y @ data.y])
    assert table.loc["zero", ["mean_sq", "F", "PR(>F)"]].isna().all()


@pytest.mark.parametrize("test", ["F", "Chisq"])
def test_type1_saturated(test):
    # No residual degrees of freedom, so no scale estimate and no tests
    data = pd.DataFrame({"y": [1.0, 2.0, 4.0], "x": [0.0, 1.0, 2.0]})
    res = fit_rank_deficient(ols, "y ~ x + I(x**2) + I(x**3)", data)
    table = anova_lm(res, test=test)
    np.testing.assert_array_equal(table["df"], [1, 1, 0, 0])
    # the residual sums of squares of y ~ 1, y ~ x and y ~ x + I(x**2) are
    # 14 / 3, 1 / 6 and 0
    np.testing.assert_allclose(table.iloc[:2]["sum_sq"], [4.5, 1 / 6])
    assert table[[test, f"PR(>{test})"]].isna().all().all()


def test_type1_large_mean_small_effect():
    # The nested effect should not disappear through subtraction of large RSS.
    data = nested_data(label_within=False)
    reference = anova_lm(fit_rank_deficient(ols, "y ~ A/B", data))
    data["y"] = data.y + 1e9
    table = anova_lm(fit_rank_deficient(ols, "y ~ A/B", data))
    # Without centering the response first, they differ by about 3e-8
    np.testing.assert_allclose(table["sum_sq"], reference["sum_sq"], rtol=1e-10)


def test_type1_covariate_in_tiny_units():
    # The fit truncated an independent column in tiny units, and the table
    # raised because the decomposition, which scales the columns, found one
    # more direction than the fit. The fit now also decides the rank on the
    # scaled columns. The zero column adds no direction.
    data = nested_data(label_within=False)
    covariate = np.linspace(-1, 1, len(data))
    data["tiny"] = 1e-100 * covariate
    data["zero"] = 0.0
    res = fit_rank_deficient(ols, "y ~ tiny + zero", data)
    table = anova_lm(res)
    nobs = len(data)
    centered = covariate - covariate.mean()
    y = data["y"].to_numpy() - data["y"].mean()
    ss_tiny = (centered @ y) ** 2 / (centered @ centered)
    ssr = y @ y - ss_tiny
    np.testing.assert_allclose(table["df"], [1, 0, nobs - 2])
    np.testing.assert_allclose(table["sum_sq"], [ss_tiny, 0, ssr], rtol=1e-10, atol=0)
    np.testing.assert_allclose(
        table.loc["tiny", "F"], ss_tiny / (ssr / (nobs - 2)), rtol=1e-10
    )


@pytest.mark.parametrize("scale", [1e-200, 1e-20, 1.0, 1e10])
def test_type1_aliased_column_scaling(scale):
    # Observation number from GH 8506 is a retained, observed covariate.
    # Even a tiny first copy must receive the effect before its later alias.
    data = nested_data(label_within=False)
    data["observation"] = np.tile(np.arange(5), 12)
    data["scaled"] = scale * data.observation
    res = fit_rank_deficient(ols, "y ~ scaled + observation", data)
    table = anova_lm(res)
    reference = anova_lm(ols("y ~ observation", data=data).fit())
    np.testing.assert_allclose(
        table.loc["scaled"], reference.loc["observation"], rtol=1e-12
    )
    np.testing.assert_array_equal(table.loc["observation", ["df", "sum_sq"]], [0, 0])


def test_type1_empty_interaction_cell():
    data = nested_data(label_within=True)
    data = data.loc[~((data.A == "A3") & (data.B == "4"))]
    res = fit_rank_deficient(ols, "y ~ A * B", data)
    table = anova_lm(res)
    mean_a = data.groupby("A", observed=True).y.transform("mean")
    mean_cell = data.groupby(["A", "B"], observed=True).y.transform("mean")
    ssr_a = np.sum((data.y - mean_a) ** 2)
    ssr_additive = ols("y ~ A + B", data=data).fit().ssr
    ssr_cells = np.sum((data.y - mean_cell) ** 2)
    expected = [
        np.sum((mean_a - data.y.mean()) ** 2),
        ssr_a - ssr_additive,
        ssr_additive - ssr_cells,
        ssr_cells,
    ]
    np.testing.assert_allclose(table["sum_sq"], expected, rtol=1e-12)
    np.testing.assert_array_equal(table["df"], [2, 3, 5, 44])
    # R 4.6.2, anova(lm(y ~ A * B, data)) on the same 55 observations
    f_value = [0.680751725332081, 0.764998685330394, 0.950863009594796]
    pvalue = [0.511487702571400, 0.519796545001068, 0.458089438874826]
    np.testing.assert_allclose(table["F"].iloc[:3], f_value, rtol=1e-12)
    np.testing.assert_allclose(table["PR(>F)"].iloc[:3], pvalue, rtol=1e-12)


@pytest.mark.parametrize("test", ["Chisq", None])
def test_type1_nested_test(test):
    # The chi-square statistic is the sum of squares divided by the scale
    # with df degrees of freedom. None leaves out the statistic.
    data = nested_data(label_within=False)
    res = fit_rank_deficient(ols, "y ~ A/B", data)
    table = anova_lm(res, test=test)
    sum_sq = [441.2333333333333, 2656.9, 18388.8]
    np.testing.assert_allclose(table["sum_sq"], sum_sq, rtol=1e-12)
    if test is None:
        assert list(table.columns) == ["df", "sum_sq", "mean_sq"]
    else:
        chisq = np.array(sum_sq[:2]) / 383.1
        np.testing.assert_allclose(table["Chisq"].iloc[:2], chisq, rtol=1e-12)
        pvalue = stats.chi2.sf(chisq, [2, 9])
        np.testing.assert_allclose(table["PR(>Chisq)"].iloc[:2], pvalue, rtol=1e-10)


@pytest.mark.parametrize("test", ["F", "Chisq"])
def test_type1_full_rank_saturated(test):
    # No residual degrees of freedom: the statistics are NaN. Before, the
    # scale was divided by zero.
    data = pd.DataFrame({"y": [1.0, 2.0, 4.0], "x": [0.0, 1.0, 2.0]})
    table = anova_lm(ols("y ~ x + I(x**2)", data=data).fit(), test=test)
    assert table[[test, f"PR(>{test})"]].isna().all().all()
    np.testing.assert_allclose(table["sum_sq"].iloc[:2], [4.5, 1 / 6])


def test_type1_wls():
    # The Type I sums of squares were computed from the unweighted data,
    # while the residual sum of squares was weighted.
    # R 4.5.2, Duration and Weight as factors, without rows 1 to 3
    # > anova(lm(log(Days + 1) ~ Duration * Weight, data, weights = ID))
    data = kidney_table.drop([0, 1, 2])
    res = wls(
        "np.log(Days+1) ~ C(Duration) * C(Weight)", data, weights=data["ID"]
    ).fit()
    table = anova_lm(res, typ=1)

    sum_sq = [20.65379078, 52.97251292, 3.255092624, 179.9735181]
    f_value = [5.852768458, 7.505543559, 0.4612059752, np.nan]
    pvalue = [0.01915790471, 0.00138934122, 0.633126655, np.nan]
    np.testing.assert_equal(table["df"].values, [1, 2, 2, 51])
    np.testing.assert_allclose(table["sum_sq"].values, sum_sq, rtol=1e-8)
    np.testing.assert_allclose(table["F"].values, f_value, rtol=1e-8)
    np.testing.assert_allclose(table["PR(>F)"].values, pvalue, rtol=1e-8)


# R car::Anova(lm(weights=)), nlme::anova.gls and car::Anova(gls), see
# results/generate_results_anova_weighted.R. The rows are the terms, for typ=3
# after the intercept.
WEIGHTED_FORMULA = "np.log(Days+1) ~ C(Duration, Sum) * C(Weight, Sum)"


@pytest.mark.parametrize(
    "typ, sum_sq, f_value, pvalue",
    [
        (
            2,
            [19.1342439713849, 52.97251292209407, 3.25509262423665],
            [5.422166843690308, 7.505543559395096, 0.461205975200848],
            [0.02388426123873576, 0.00138934121951956, 0.63312665500977183],
        ),
        (
            3,
            [950.43363314475289, 18.78766673370393, 53.58247643583562]
            + [3.25509262423665],
            [269.329153569635309, 5.323955510911739, 7.591967772057271]
            + [0.461205975200848],
            [5.40099477534969e-22, 2.51283534956976e-02, 1.29971606555292e-03]
            + [6.33126655009772e-01],
        ),
    ],
)
def test_type23_wls(typ, sum_sq, f_value, pvalue):
    data = kidney_table.drop([0, 1, 2])
    res = wls(WEIGHTED_FORMULA, data, weights=data["ID"]).fit()
    table = anova_lm(res, typ=typ)
    np.testing.assert_allclose(table["sum_sq"], [*sum_sq, 179.973518083514], rtol=1e-10)
    np.testing.assert_allclose(table["F"].iloc[:-1], f_value, rtol=1e-10)
    np.testing.assert_allclose(table["PR(>F)"].iloc[:-1], pvalue, rtol=1e-10)


@pytest.mark.parametrize(
    "typ, test, statistic, pvalue",
    [
        (
            1,
            "F",
            [4.943016804642145, 3.284886111991897, 0.160240946918504],
            [3.06539478786255e-02, 4.55071309568390e-02, 8.52365739553974e-01],
        ),
        (
            2,
            "Chisq",
            [3.307045993674000, 6.569772223983796, 0.320481893837008],
            [0.0689833910942071, 0.0374448493698862, 0.8519384922799329],
        ),
        (
            3,
            "F",
            [61.846780480810445, 3.210615158459503, 3.125767170453462]
            + [0.160240946918504],
            [2.36949528663991e-10, 7.90956382685713e-02, 5.24164578077081e-02]
            + [8.52365739553974e-01],
        ),
        (
            3,
            "Chisq",
            [61.846780480810402, 3.210615158459504, 6.251534340906928]
            + [0.320481893837008],
            [3.71248888789728e-15, 7.31619718859355e-02, 4.39032394323622e-02]
            + [8.51938492279933e-01],
        ),
    ],
)
def test_gls_known_correlation(typ, test, statistic, pvalue):
    # correlation 0.5^|i - j|
    data = kidney_table.drop([0, 1, 2])
    obs = np.arange(len(data))
    sigma = 0.5 ** np.abs(obs[:, None] - obs)
    table = anova_lm(gls(WEIGHTED_FORMULA, data, sigma=sigma).fit(), typ=typ, test=test)
    np.testing.assert_allclose(table[test].iloc[:-1], statistic, rtol=1e-10)
    np.testing.assert_allclose(table[f"PR(>{test})"].iloc[:-1], pvalue, rtol=1e-10)


def test_type1_glsar():
    # R 4.6.2 anova(lm) of the quasi-differenced data
    data = kidney_table.drop([0, 1, 2])
    table = anova_lm(glsar(WEIGHTED_FORMULA, data, rho=0.5).fit(), typ=1)
    sum_sq = [3.523086086630463, 3.764104252610509, 0.231506345122512]
    f_value = [5.427495449480797, 2.899398169681700, 0.178323720139366]
    pvalue = [2.39008252051735e-02, 6.43619719031610e-02, 8.37201295177212e-01]
    np.testing.assert_allclose(table["sum_sq"], [*sum_sq, 32.4559100917117], rtol=1e-10)
    np.testing.assert_allclose(table["F"].iloc[:-1], f_value, rtol=1e-10)
    np.testing.assert_allclose(table["PR(>F)"].iloc[:-1], pvalue, rtol=1e-10)


@pytest.mark.parametrize("model", ["wls", "gls", "glsar", "ols_offset"])
def test_type1_whitened_sequential_ssr(model):
    # A Type I sum of squares is the reduction in the residual sum of
    # squares, ssr, when the term is added to the preceding terms
    rng = np.random.default_rng(11497)
    nobs = 40
    data = pd.DataFrame(
        {
            "a": rng.choice(["u", "v", "w"], size=nobs),
            "x": rng.standard_normal(nobs),
        }
    )
    data["y"] = 0.5 * data["x"] + rng.standard_normal(nobs)
    if model == "wls":
        kwargs = {"weights": rng.uniform(0.2, 5, size=nobs)}
    elif model == "gls":
        sigma = np.diag(rng.uniform(0.2, 5, size=nobs))
        sigma[0, 1] = sigma[1, 0] = 0.1
        kwargs = {"sigma": sigma}
    elif model == "glsar":
        # all fits use the AR(1) coefficient of the iterative fit of the
        # full model, with which its data are whitened
        full = glsar("y ~ a + x", data, rho=1)
        full_res = full.iterative_fit(maxiter=5)
        kwargs = {"rho": full.rho}
    else:
        kwargs = {"offset": rng.standard_normal(nobs)}
    func = {"wls": wls, "gls": gls, "glsar": glsar, "ols_offset": ols}[model]
    ssr = [
        func(formula, data, **kwargs).fit().ssr
        for formula in ["y ~ 1", "y ~ a", "y ~ a + x"]
    ]
    if model != "glsar":
        full_res = func("y ~ a + x", data, **kwargs).fit()
    table = anova_lm(full_res, typ=1)
    np.testing.assert_allclose(
        table["sum_sq"].values, [ssr[0] - ssr[1], ssr[1] - ssr[2], ssr[2]], rtol=1e-10
    )


def kidney_models():
    data = kidney_table
    formulas = [
        "np.log(Days+1) ~ 1",
        "np.log(Days+1) ~ C(Duration)",
        "np.log(Days+1) ~ C(Duration) + C(Weight)",
        "np.log(Days+1) ~ C(Duration) * C(Weight)",
    ]
    return [ols(formula, data).fit() for formula in formulas]


# R 4.5.2, the sequence of models of kidney_models
# d <- read.table("kidney.txt", header = TRUE)  # kidney_table
# d$logDays <- log(d$Days + 1)
# d$Duration <- factor(d$Duration); d$Weight <- factor(d$Weight)
# m0 <- lm(logDays ~ 1, d); m1 <- lm(logDays ~ Duration, d)
# m2 <- lm(logDays ~ Duration + Weight, d); m3 <- lm(logDays ~ Duration * Weight, d)
# a <- anova(m0, m1, m2, m3, test = "Chisq")
# a[["Sum of Sq"]] / (deviance(m3) / df.residual(m3)); a[["Pr(>Chi)"]]
kidney_chisq = np.array([4.358292810, 31.613489565, 1.184080879])
kidney_chisq_pvalue = np.array([3.682919577e-02, 1.365268167e-07, 5.531973666e-01])


def test_anova_lm_chisq_compare():
    table = anova_lm(*kidney_models(), test="Chisq")
    np.testing.assert_allclose(
        table["Chisq"].values, np.r_[np.nan, kidney_chisq], rtol=1e-8
    )
    np.testing.assert_allclose(
        table["Pr(>Chisq)"].values, np.r_[np.nan, kidney_chisq_pvalue], rtol=1e-8
    )
    # anova(m2, m3, test = "Chisq")
    table = anova_lm(*kidney_models()[2:], test="Chisq")
    np.testing.assert_allclose(
        table["Pr(>Chisq)"].values, [np.nan, 0.5531973666], rtol=1e-8
    )


def test_anova_lm_chisq_scale():
    # a <- anova(m0, m1, m2, m3, test = "Chisq", scale = 1.7)
    # a[["Sum of Sq"]] / 1.7; a[["Pr(>Chi)"]]
    table = anova_lm(*kidney_models(), test="Chisq", scale=1.7)
    np.testing.assert_allclose(
        table["Chisq"].values,
        [np.nan, 1.376289901795394, 9.983112273796037, 0.373916721019593],
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        table["Pr(>Chisq)"].values,
        [np.nan, 0.240734124289468, 0.00679508218249545, 0.829478274718814],
        rtol=1e-8,
    )


def test_anova_lm_chisq_typ1():
    # The sequential sums of squares are the reductions of the ssr of the
    # nested models, so the statistics are the same as in R's comparison
    table = anova_lm(kidney_models()[-1], typ=1, test="Chisq")
    np.testing.assert_allclose(
        table["Chisq"].values, np.r_[kidney_chisq, np.nan], rtol=1e-8
    )
    np.testing.assert_allclose(
        table["PR(>Chisq)"].values, np.r_[kidney_chisq_pvalue, np.nan], rtol=1e-8
    )


def test_anova_lm_lrt_alias():
    # "LRT" is an alias of "Chisq", anova(m0, m1, m2, m3, test = "LRT") has
    # the p-values of test = "Chisq"
    models = kidney_models()
    for args in (models, models[-1:]):
        table = anova_lm(*args, test="LRT")
        pd.testing.assert_frame_equal(table, anova_lm(*args, test="Chisq"))
    table = anova_lm(*models, test="LRT")
    np.testing.assert_allclose(
        table["Pr(>Chisq)"].values, np.r_[np.nan, kidney_chisq_pvalue], rtol=1e-8
    )


# R 4.6.2, the models of kidney_models
# a <- anova(m0, m1, m2, m3, test = "Cp"); a$Cp
# a <- anova(m0, m1, m2, m3, test = "Cp", scale = 1.7); a$Cp
kidney_cp = {
    None: [50.0095140674042, 48.7434952323222, 33.9195523628094, 35.4312419330165],
    1.7: [52.3358400694340, 53.3961472363819, 43.2248563709286, 49.3891979451953],
}


@pytest.mark.parametrize("scale", [None, 1.7])
def test_anova_lm_cp_compare(scale):
    # Mallows' Cp of each model, ssr + 2 * scale * (nobs - df_resid), and no
    # p-value. Both were 0.
    table = anova_lm(*kidney_models(), test="Cp", scale=scale)
    assert list(table.columns) == ["df_resid", "ssr", "df_diff", "ss_diff", "Cp"]
    np.testing.assert_allclose(table["Cp"].values, kidney_cp[scale], rtol=1e-10)


def test_anova_lm_none_compare():
    # test=None leaves out the statistic and its p-value, which were columns
    # named None and "Pr(>None)" holding 0.
    # R 4.6.2, a <- anova(m0, m1, m2, m3, test = NULL)
    table = anova_lm(*kidney_models(), test=None)
    assert list(table.columns) == ["df_resid", "ssr", "df_diff", "ss_diff"]
    np.testing.assert_allclose(
        table["ssr"].values,
        [48.9358400694340, 46.5961472363819, 29.6248563709286, 28.9891979451953],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        table["ss_diff"].values,
        [np.nan, 2.339692833052169, 16.971290865453263, 0.635658425733308],
        rtol=1e-10,
    )
    np.testing.assert_equal(table["df_diff"].values, [0, 1, 2, 2])


def test_anova_lm_none_typ1():
    # R 4.6.2, anova(m3), which ignores test
    table = anova_lm(kidney_models()[-1], typ=1, test=None)
    assert list(table.columns) == ["df", "sum_sq", "mean_sq"]
    np.testing.assert_equal(table["df"].values, [1, 2, 2, 54])
    np.testing.assert_allclose(
        table["sum_sq"].values,
        [2.339692833052168, 16.97129086545328, 0.635658425733308, 28.98919794519528],
        rtol=1e-10,
    )


@pytest.mark.parametrize("typ", [1, 2, 3])
def test_anova_lm_cp_single_raises(typ):
    # A table of a single model had a column Cp and a p-value, both 0
    with pytest.raises(ValueError, match="test='Cp' is only available for model"):
        anova_lm(kidney_models()[-1], typ=typ, test="Cp")


@pytest.mark.parametrize("test", ["chisq", "f", "LRt", "Wald", ""])
@pytest.mark.parametrize("typ", [1, 2, 3])
def test_anova_lm_test_invalid(test, typ):
    # Any other value gave a statistic and a p-value of 0
    models = kidney_models()
    match = "test must be one of: 'F', 'Chisq', 'LRT', 'Cp'"
    with pytest.raises(ValueError, match=match):
        anova_lm(models[-1], typ=typ, test=test)
    with pytest.raises(ValueError, match=match):
        anova_lm(*models, test=test)
    with pytest.raises(TypeError, match="test must be a string or None"):
        anova_lm(models[-1], typ=typ, test=1)
    with pytest.raises(TypeError, match="test must be a string or None"):
        anova_lm(*models, test=1)


@pytest.mark.parametrize("test", ["Chisq", "LRT", None])
@pytest.mark.parametrize("typ", [2, 3])
@pytest.mark.parametrize("robust", [None, "hc3"])
def test_anova_lm_typ23_test(typ, robust, test):
    # The sums of squares are the same for every test, and the Wald
    # chi-square statistic is df times the F statistic
    data = kidney_table.drop([0, 1, 2])
    res = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", data).fit()
    table_f = anova_lm(res, typ=typ, robust=robust)
    table = anova_lm(res, typ=typ, robust=robust, test=test)
    np.testing.assert_allclose(table["sum_sq"], table_f["sum_sq"], rtol=1e-12)
    np.testing.assert_equal(table["df"].values, table_f["df"].values)
    if test is None:
        assert list(table.columns) == ["sum_sq", "df"]
        np.testing.assert_allclose(table.loc["Residual", "sum_sq"], res.ssr)
    else:
        chisq = table_f["F"].values * table_f["df"].values
        np.testing.assert_allclose(table["Chisq"].values, chisq, rtol=1e-12)
        pvalue = stats.chi2.sf(chisq, table_f["df"].values)
        np.testing.assert_allclose(table["PR(>Chisq)"].values, pvalue, rtol=1e-12)
        assert np.isnan(table["Chisq"].iloc[-1])


@pytest.mark.parametrize("typ", [2, 3])
def test_saturated_model(typ):
    # without residual degrees of freedom the scale is not finite
    data = pd.DataFrame({"y": [1.0, 2.0, 4.0], "x": [0.0, 1.0, 3.0], "z": [1.0, 0.0, 1.0]})
    res = ols("y ~ x + z", data).fit()
    assert res.df_resid == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="nan covariance"):
            anova_lm(res, typ=typ)


# Reference values from R 4.6.2, car 3.1-5 and effectsize 1.0.3, on the
# anes96 data:
#   d$vote <- factor(d$vote); d$educ <- factor(d$educ)
#   fit <- lm(TVnews ~ educ * vote, d,
#             contrasts = list(educ = contr.sum, vote = contr.sum))
#   tab <- anova(fit)  # typ 1, car::Anova(fit, type = 2) and (fit, type = 3)
#   effectsize::eta_squared(tab, partial = TRUE)
#   effectsize::omega_squared(tab, partial = TRUE)
# The rows are educ, vote and educ:vote. effectsize has no row for the
# intercept and reports a negative omega squared as 0, as for vote in the Type I
# and II tables.
ETA_SQ_PARTIAL = {
    1: [1.20257889085922e-02, 1.36538716986367e-05, 1.58044430820859e-02],
    2: [1.18291672504661e-02, 1.36538716986542e-05, 1.58044430820860e-02],
    3: [0.01639168404367577, 0.00161796149386863, 0.01580444308208600],
}
OMEGA_SQ_PARTIAL = {
    1: [0.00560413387152446, 0.0, 0.00937542016118007],
    2: [0.00540790225402785, 0.0, 0.00937542016118013],
    3: [0.009961537906115233, 0.000536938965532469, 0.009375420161180132],
}
EFFECT_SIZE_TERMS = [
    "C(educ, Sum)",
    "C(vote, Sum)",
    "C(educ, Sum):C(vote, Sum)",
]
EFFECT_SIZE_COLUMNS = ["eta_sq_partial", "omega_sq_partial"]


@pytest.fixture(scope="module")
def anes_res():
    data = anes96.load_pandas().data
    return ols("TVnews ~ C(educ, Sum) * C(vote, Sum)", data=data).fit()


@pytest.mark.parametrize("typ", [1, 2, 3])
def test_anova_lm_effect_size(anes_res, typ):
    table = anova_lm(anes_res, typ=typ, effect_size="partial")
    default = anova_lm(anes_res, typ=typ)
    assert list(table.columns) == [*default.columns, *EFFECT_SIZE_COLUMNS]
    pd.testing.assert_frame_equal(table[default.columns], default)

    terms = table.loc[EFFECT_SIZE_TERMS]
    np.testing.assert_allclose(
        terms["eta_sq_partial"], ETA_SQ_PARTIAL[typ], rtol=1e-9
    )
    # atol for the value that is reported as 0
    np.testing.assert_allclose(
        terms["omega_sq_partial"], OMEGA_SQ_PARTIAL[typ], rtol=1e-9, atol=1e-15
    )
    others = [name for name in table.index if name not in EFFECT_SIZE_TERMS]
    assert others == (["Intercept", "Residual"] if typ == 3 else ["Residual"])
    assert table.loc[others, EFFECT_SIZE_COLUMNS].isna().all(axis=None)


@pytest.mark.parametrize("test", ["Chisq", None])
@pytest.mark.parametrize("typ", [1, 2, 3])
def test_anova_lm_effect_size_test_option(anes_res, typ, test):
    # the effect sizes do not depend on the test statistic
    table = anova_lm(anes_res, typ=typ, test=test, effect_size="partial")
    expected = anova_lm(anes_res, typ=typ, effect_size="partial")
    pd.testing.assert_frame_equal(
        table[EFFECT_SIZE_COLUMNS], expected[EFFECT_SIZE_COLUMNS]
    )


def test_anova_lm_effect_size_zero_df_term():
    # the redundant term of a Type I table has no effect size
    data = kidney_table.assign(duplicate=kidney_table["Duration"])
    res = fit_rank_deficient(ols, "Days ~ Duration + duplicate", data)
    table = anova_lm(res, effect_size="partial")
    assert table.loc["duplicate", "df"] == 0
    assert table.loc["duplicate", EFFECT_SIZE_COLUMNS].isna().all()
    assert table.loc["Duration", EFFECT_SIZE_COLUMNS].notna().all()


def test_anova_lm_effect_size_saturated():
    # no residual degrees of freedom, so that there is no residual variance
    data = pd.DataFrame({"y": [1.0, 2.0, 4.0], "x": [0.0, 1.0, 3.0]})
    data["z"] = [1.0, 0.0, 1.0]
    res = ols("y ~ x + z", data).fit()
    assert res.df_resid == 0
    table = anova_lm(res, effect_size="partial")
    assert table[EFFECT_SIZE_COLUMNS].isna().all(axis=None)


@pytest.mark.parametrize(
    "value, error, match",
    [
        ("eta", ValueError, "effect_size must be one of: 'partial'"),
        (True, TypeError, "effect_size must be a string or None"),
    ],
)
def test_anova_lm_effect_size_invalid(anes_res, value, error, match):
    with pytest.raises(error, match=match):
        anova_lm(anes_res, effect_size=value)


@pytest.mark.parametrize("typ", [2, 3])
def test_anova_lm_effect_size_robust_raises(anes_res, typ):
    with pytest.raises(NotImplementedError, match="robust covariance"):
        anova_lm(anes_res, typ=typ, robust="hc3", effect_size="partial")


def test_anova_lm_effect_size_comparison_raises():
    models = kidney_models()
    with pytest.raises(NotImplementedError, match="single model"):
        anova_lm(*models, effect_size="partial")
    pd.testing.assert_frame_equal(
        anova_lm(*models, effect_size=None), anova_lm(*models)
    )
