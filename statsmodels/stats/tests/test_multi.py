"""Tests for multipletests and fdr pvalue corrections

Author : Josef Perktold


['b', 's', 'sh', 'hs', 'h', 'fdr_i', 'fdr_n', 'fdr_tsbh']
are tested against R:multtest

'hommel' is tested against R stats p_adjust (not available in multtest

'fdr_gbs' is tested against R:mutoss

"""

from statsmodels.compat.python import PYTHON_IMPL_WASM

from fractions import Fraction
from math import inf
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy.stats.distributions import norm

from statsmodels.stats.multitest import (
    NullDistribution,
    fdrcorrection,
    fdrcorrection_twostage,
    local_fdr,
    local_fdr_correction,
    multipletests,
    multitest_alias,
    multitest_methods_names,
)

pval0 = np.array([
    0.838541367553,  0.642193923795,  0.680845947633,
    0.967833824309,  0.71626938238,  0.177096952723,  5.23656777208e-005,
    0.0202732688798,  0.00028140506198,  0.0149877310796])

res_multtest1 = np.array([
    [5.2365677720800003e-05,   5.2365677720800005e-04,
     5.2365677720800005e-04,   5.2365677720800005e-04,
     5.2353339704891422e-04,   5.2353339704891422e-04,
     5.2365677720800005e-04,   1.5337740764175588e-03,
     5.23656777e-04,],
    [2.8140506198000000e-04,   2.8140506197999998e-03,
     2.5326455578199999e-03,   2.5326455578199999e-03,
     2.8104897961789277e-03,   2.5297966317768816e-03,
     1.4070253098999999e-03,   4.1211324652269442e-03,
     2.29039384e-03,],
    [1.4987731079600001e-02,   1.4987731079600000e-01,
     1.1990184863680001e-01,   1.1990184863680001e-01,
     1.4016246580579017e-01,   1.1379719679449507e-01,
     4.9959103598666670e-02,   1.4632862843720582e-01,
     9.99593191e-02,],
    [2.0273268879800001e-02,   2.0273268879799999e-01,
     1.4191288215860001e-01,   1.4191288215860001e-01,
     1.8520270949069695e-01,   1.3356756197485375e-01,
     5.0683172199499998e-02,   1.4844940238274187e-01,
     9.99593191e-02,],
    [1.7709695272300000e-01,   1.0000000000000000e+00,
     1.0000000000000000e+00,   9.6783382430900000e-01,
     8.5760763426056130e-01,   6.8947825122356643e-01,
     3.5419390544599999e-01,   1.0000000000000000e+00,
     1.0000000000000000e+00,],
    [6.4219392379499995e-01,   1.0000000000000000e+00,
     1.0000000000000000e+00,   9.6783382430900000e-01,
     9.9996560644133570e-01,   9.9413539782557070e-01,
     8.9533672797500008e-01,   1.0000000000000000e+00,
     1.0000000000000000e+00,],
    [6.8084594763299999e-01,   1.0000000000000000e+00,
     1.0000000000000000e+00,   9.6783382430900000e-01,
     9.9998903512635740e-01,   9.9413539782557070e-01,
     8.9533672797500008e-01,   1.0000000000000000e+00,
     1.0000000000000000e+00,],
    [7.1626938238000004e-01,   1.0000000000000000e+00,
     1.0000000000000000e+00,   9.6783382430900000e-01,
     9.9999661886871472e-01,   9.9413539782557070e-01,
     8.9533672797500008e-01,   1.0000000000000000e+00,
     1.0000000000000000e+00,],
    [8.3854136755300002e-01,   1.0000000000000000e+00,
     1.0000000000000000e+00,   9.6783382430900000e-01,
     9.9999998796038225e-01,   9.9413539782557070e-01,
     9.3171263061444454e-01,   1.0000000000000000e+00,
     1.0000000000000000e+00],
    [9.6783382430900000e-01,   1.0000000000000000e+00,
     1.0000000000000000e+00,   9.6783382430900000e-01,
     9.9999999999999878e-01,   9.9413539782557070e-01,
     9.6783382430900000e-01,   1.0000000000000000e+00,
     1.0000000000000000e+00,]])

res_multtest2_columns = [
    "rawp", "Bonferroni", "Holm", "Hochberg", "SidakSS", "SidakSD",
    "BH", "BY", "ABH", "TSBH_0.05"]

rmethods = {
    "rawp": (0, "pval"),
    "Bonferroni": (1, "b"),
    "Holm": (2, "h"),
    "Hochberg": (3, "sh"),
    "SidakSS": (4, "s"),
    "SidakSD": (5, "hs"),
    "BH": (6, "fdr_i"),
    "BY": (7, "fdr_n"),
    "TSBH_0.05": (9, "fdr_tsbh")
}

NA = np.nan
# all rejections, except for Bonferroni and Sidak
res_multtest2 = np.array([
     0.002, 0.004, 0.006, 0.008, 0.01, 0.012, 0.012, 0.024, 0.036, 0.048,
     0.06, 0.072, 0.012, 0.02, 0.024, 0.024, 0.024, 0.024, 0.012, 0.012,
     0.012, 0.012, 0.012, 0.012, 0.01194015976019192, 0.02376127616613988,
     0.03546430060660932, 0.04705017875634587, 0.058519850599,
     0.06987425045000606, 0.01194015976019192, 0.01984063872102404,
     0.02378486270400004, 0.023808512, 0.023808512, 0.023808512, 0.012,
     0.012, 0.012, 0.012, 0.012, 0.012, 0.0294, 0.0294, 0.0294, 0.0294,
     0.0294, 0.0294, NA, NA, NA, NA, NA, NA, 0, 0, 0, 0, 0, 0
    ]).reshape(6, 10, order="F")

res_multtest3 = np.array([
     0.001, 0.002, 0.003, 0.004, 0.005, 0.05, 0.06, 0.07, 0.08, 0.09, 0.01,
     0.02, 0.03, 0.04, 0.05, 0.5, 0.6, 0.7, 0.8, 0.9, 0.01, 0.018, 0.024,
     0.028, 0.03, 0.25, 0.25, 0.25, 0.25, 0.25, 0.01, 0.018, 0.024, 0.028,
     0.03, 0.09, 0.09, 0.09, 0.09, 0.09, 0.00995511979025177,
     0.01982095664805061, 0.02959822305108317, 0.03928762649718986,
     0.04888986953422814, 0.4012630607616213, 0.4613848859051006,
     0.5160176928207072, 0.5656115457763677, 0.6105838818818925,
     0.00995511979025177, 0.0178566699880266, 0.02374950634358763,
     0.02766623106147537, 0.02962749064373438, 0.2262190625000001,
     0.2262190625000001, 0.2262190625000001, 0.2262190625000001,
     0.2262190625000001, 0.01, 0.01, 0.01, 0.01, 0.01, 0.08333333333333334,
     0.0857142857142857, 0.0875, 0.0888888888888889, 0.09,
     0.02928968253968254, 0.02928968253968254, 0.02928968253968254,
     0.02928968253968254, 0.02928968253968254, 0.2440806878306878,
     0.2510544217687075, 0.2562847222222222, 0.2603527336860670,
     0.2636071428571428, NA, NA, NA, NA, NA, NA, NA, NA, NA, NA, 0.005,
     0.005, 0.005, 0.005, 0.005, 0.04166666666666667, 0.04285714285714286,
     0.04375, 0.04444444444444445, 0.045
    ]).reshape(10, 10, order="F")

res0_large = np.array([
     0.00031612, 0.0003965, 0.00048442, 0.00051932, 0.00101436, 0.00121506,
     0.0014516, 0.00265684, 0.00430043, 0.01743686, 0.02080285, 0.02785414,
     0.0327198, 0.03494679, 0.04206808, 0.08067095, 0.23882767, 0.28352304,
     0.36140401, 0.43565145, 0.44866768, 0.45368782, 0.48282088,
     0.49223781, 0.55451638, 0.6207473, 0.71847853, 0.72424145, 0.85950263,
     0.89032747, 0.0094836, 0.011895, 0.0145326, 0.0155796, 0.0304308,
     0.0364518, 0.043548, 0.0797052, 0.1290129, 0.5231058, 0.6240855,
     0.8356242, 0.981594, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
     1, 0.0094836, 0.0114985, 0.01356376, 0.01402164, 0.02637336,
     0.0303765, 0.0348384, 0.06110732, 0.09460946, 0.36617406, 0.416057,
     0.52922866, 0.5889564, 0.59409543, 0.67308928, 1, 1, 1, 1, 1, 1, 1, 1,
     1, 1, 1, 1, 1, 1, 1, 0.0094836, 0.0114985, 0.01356376, 0.01402164,
     0.02637336, 0.0303765, 0.0348384, 0.06110732, 0.09460946, 0.36617406,
     0.416057, 0.52922866, 0.5889564, 0.59409543, 0.67308928, 0.89032747,
     0.89032747, 0.89032747, 0.89032747, 0.89032747, 0.89032747,
     0.89032747, 0.89032747, 0.89032747, 0.89032747, 0.89032747,
     0.89032747, 0.89032747, 0.89032747, 0.89032747, 0.009440257627368331,
     0.01182686507401931, 0.01443098172617119, 0.01546285007478554,
     0.02998742566629453, 0.03581680249125385, 0.04264369065603335,
     0.0767094173291795, 0.1212818694859857, 0.410051586220387,
     0.4677640287633493, 0.5715077903157826, 0.631388450393325,
     0.656016359012282, 0.724552174001554, 0.919808283456286,
     0.999721715014484, 0.9999547032674126, 0.9999985652190126,
     0.999999964809746, 0.999999982525548, 0.999999986719131,
     0.999999997434160, 0.999999998521536, 0.999999999970829,
     0.999999999999767, 1, 1, 1, 1, 0.009440257627368331,
     0.01143489901147732, 0.0134754287611275, 0.01392738605848343,
     0.0260416568490015, 0.02993768724817902, 0.0342629726119179,
     0.0593542206208364, 0.09045742964699988, 0.308853956167216,
     0.343245865702423, 0.4153483370083637, 0.4505333180190900,
     0.453775200643535, 0.497247406680671, 0.71681858015803,
     0.978083969553718, 0.986889206426321, 0.995400461639735,
     0.9981506396214986, 0.9981506396214986, 0.9981506396214986,
     0.9981506396214986, 0.9981506396214986, 0.9981506396214986,
     0.9981506396214986, 0.9981506396214986, 0.9981506396214986,
     0.9981506396214986, 0.9981506396214986, 0.0038949, 0.0038949,
     0.0038949, 0.0038949, 0.0060753, 0.0060753, 0.006221142857142857,
     0.00996315, 0.01433476666666667, 0.05231058, 0.05673504545454545,
     0.06963535, 0.07488597857142856, 0.07488597857142856, 0.08413616,
     0.15125803125, 0.421460594117647, 0.4725384, 0.570637910526316,
     0.6152972625, 0.6152972625, 0.6152972625, 0.6152972625, 0.6152972625,
     0.665419656, 0.7162468846153845, 0.775972982142857, 0.775972982142857,
     0.889140651724138, 0.89032747, 0.01556007537622183,
     0.01556007537622183, 0.01556007537622183, 0.01556007537622183,
     0.02427074531648065, 0.02427074531648065, 0.02485338565390302,
     0.0398026560334295, 0.0572672083580799, 0.2089800939109816,
     0.2266557764630925, 0.2781923271071372, 0.2991685206792373,
     0.2991685206792373, 0.336122876445059, 0.6042738882921044, 1, 1, 1, 1,
     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.00220711, 0.00220711, 0.00220711,
     0.00220711, 0.00344267, 0.00344267, 0.003525314285714285, 0.005645785,
     0.00812303444444444, 0.029642662, 0.0321498590909091,
     0.03946003166666667, 0.04243538785714285, 0.04243538785714285,
     0.0476771573333333, 0.085712884375, 0.23882767, 0.26777176,
     0.323361482631579, 0.34866844875, 0.34866844875, 0.34866844875,
     0.34866844875, 0.34866844875, 0.3770711384, 0.4058732346153846,
     0.4397180232142857, 0.4397180232142857, 0.503846369310345,
     0.504518899666667, 0.00272643, 0.00272643, 0.00272643, 0.00272643,
     0.00425271, 0.00425271, 0.0043548, 0.006974205, 0.01003433666666667,
     0.036617406, 0.03971453181818182, 0.048744745, 0.052420185,
     0.052420185, 0.058895312, 0.105880621875, 0.295022415882353,
     0.33077688, 0.399446537368421, 0.43070808375, 0.43070808375,
     0.43070808375, 0.43070808375, 0.43070808375, 0.4657937592,
     0.5013728192307692, 0.5431810875, 0.5431810875, 0.622398456206897,
     0.623229229
    ]).reshape(30, 10, order="F")


class CheckMultiTestsMixin:

    @pytest.mark.parametrize("key,val", sorted(rmethods.items()))
    def test_multi_pvalcorrection_rmethods(self, key, val):
        # test against R package multtest mt.rawp2adjp

        res_multtest = self.res2
        pval0 = res_multtest[:, 0]

        if val[1] in self.methods:
            reject, pvalscorr = multipletests(pval0,
                                              alpha=self.alpha,
                                              method=val[1])[:2]
            assert_almost_equal(pvalscorr, res_multtest[:, val[0]], 15)
            assert_equal(reject, pvalscorr <= self.alpha)

    def test_multi_pvalcorrection(self):
        # test against R package multtest mt.rawp2adjp

        res_multtest = self.res2
        pval0 = res_multtest[:, 0]

        pvalscorr = np.sort(fdrcorrection(pval0, method="n")[1])
        assert_almost_equal(pvalscorr, res_multtest[:, 7], 15)
        pvalscorr = np.sort(fdrcorrection(pval0, method="i")[1])
        assert_almost_equal(pvalscorr, res_multtest[:, 6], 15)


class TestMultiTests1(CheckMultiTestsMixin):
    @classmethod
    def setup_class(cls):
        cls.methods = ["b", "s", "sh", "hs", "h", "fdr_i", "fdr_n"]
        cls.alpha = 0.1
        cls.res2 = res_multtest1


def test_local_fdr_correction_reference():
    # res_multtest1[:, 8] holds reference lfdr values for pval0; this is the
    # only one of the res_multtest arrays with an lfdr reference column, the
    # others reuse that column position for the (untested) ABH method or NA
    lvals = np.sort(local_fdr_correction(pval0).lfdr)
    assert_almost_equal(lvals, np.sort(res_multtest1[:, 8]), 8)


@pytest.mark.parametrize(
    "pvals, null_proportion, expected_fdr, expected_lfdr",
    [
        # distinct p-values, conservative (default) null_proportion
        (
            [0.0005, 0.003, 0.012, 0.02, 0.031, 0.045, 0.09, 0.14, 0.31,
             0.52, 0.61, 0.77, 0.83, 0.91, 0.98],
            1.0,
            [0.0075000000000000006, 0.022499999999999999,
             0.058846153846153847, 0.074999999999999997,
             0.092999999999999999, 0.11249999999999999,
             0.19285714285714284, 0.26250000000000001,
             0.49380530973451325, 0.69850746268656716,
             0.76783216783216779, 0.8716981132075472,
             0.9054545454545454, 0.94682080924855494,
             0.97999999999999998],
            [0.0074999999999999997, 0.037500000000000006, 0.1275, 0.1275,
             0.16500000000000004, 0.20999999999999985,
             0.67500000000000016, 0.75000000000000044, 1, 1, 1, 1, 1, 1,
             1],
        ),
        # same p-values, non-conservative null_proportion
        (
            [0.0005, 0.003, 0.012, 0.02, 0.031, 0.045, 0.09, 0.14, 0.31,
             0.52, 0.61, 0.77, 0.83, 0.91, 0.98],
            0.7,
            [0.0052500000000000003, 0.01575, 0.041192307692307688, 0.0525,
             0.065099999999999991, 0.078750000000000001,
             0.13500000000000001, 0.18375, 0.34566371681415931,
             0.48895522388059698, 0.53748251748251741,
             0.61018867924528297, 0.63381818181818184,
             0.66277456647398847, 0.68599999999999994],
            [0.0052499999999999995, 0.026249999999999999,
             0.089249999999999996, 0.089249999999999996,
             0.11550000000000001, 0.14699999999999988,
             0.47250000000000009, 0.52500000000000024, 1, 1, 1, 1, 1, 1,
             1],
        ),
        # tied p-values: exercises the repeated-support-point handling
        (
            [0.001, 0.02, 0.02, 0.02, 0.15, 0.15, 0.4, 0.4, 0.4, 0.4, 0.8,
             0.95],
            0.9,
            [0.010800000000000002, 0.054000000000000006,
             0.054000000000000006, 0.054000000000000006,
             0.26765217391304347, 0.26765217391304347,
             0.43200000000000005, 0.43200000000000005,
             0.43200000000000005, 0.43200000000000005,
             0.75428571428571434, 0.85499999999999998],
            [0.010800000000000001, 0.068400000000000002,
             0.068400000000000002, 0.068400000000000002,
             0.68399999999999994, 0.68399999999999994,
             0.68399999999999994, 0.68399999999999994,
             0.68399999999999994, 0.68399999999999994, 1, 1],
        ),
        # unsorted input, same values as the first case (exercises the
        # is_sorted=False branch)
        (
            [0.0005, 0.031, 0.98, 0.31, 0.52, 0.02, 0.003, 0.77, 0.83,
             0.61, 0.09, 0.91, 0.14, 0.012, 0.045],
            1.0,
            [0.0075000000000000006, 0.092999999999999999,
             0.97999999999999998, 0.49380530973451325,
             0.69850746268656716, 0.074999999999999997,
             0.022499999999999999, 0.8716981132075472,
             0.9054545454545454, 0.76783216783216779,
             0.19285714285714284, 0.94682080924855494,
             0.26250000000000001, 0.058846153846153847,
             0.11249999999999999],
            [0.0074999999999999997, 0.16500000000000004, 1, 1, 1, 0.1275,
             0.037500000000000006, 1, 1, 1, 0.67500000000000016, 1,
             0.75000000000000044, 0.1275, 0.20999999999999985],
        ),
    ],
)
def test_local_fdr_correction_against_r_fdrtool(
    pvals, null_proportion, expected_fdr, expected_lfdr
):
    # Reference values were generated with R 4.6.1 and the fdrtool package
    # (Strimmer 2008, the method cited in local_fdr_correction's docstring),
    # whose grenander() function computes the same Grenander (1956) least
    # concave majorant of the empirical cdf used here. R's F.knots agree
    # exactly with our lcm_cdf, so the density (slope) at each p-value was
    # derived directly from consecutive (knot, height) pairs rather than
    # from grenander()'s f.knots, whose indexing is offset by one relative
    # to x.knots. Generated with the following R script:
    #
    #   library(fdrtool)
    #   options(digits = 17)
    #
    #   local_fdr_correction_ref <- function(pvals, null_proportion = 1.0) {
    #     g <- grenander(ecdf(pvals), type = "decreasing")
    #     knots <- c(0, g$x.knots)
    #     heights <- c(0, g$F.knots)
    #     lcm_cdf <- approx(knots, heights, xout = pvals, rule = 2)$y
    #     slope_at <- function(p) {
    #       j <- which(knots >= p)[1]
    #       (heights[j] - heights[j - 1]) / (knots[j] - knots[j - 1])
    #     }
    #     slopes <- vapply(pvals, slope_at, numeric(1))
    #     lfdr <- pmin(1, null_proportion / slopes)
    #     fdr <- pmin(1, null_proportion * pvals / lcm_cdf)
    #     list(fdr = fdr, lfdr = lfdr)
    #   }
    #
    #   p <- c(0.0005, 0.003, 0.012, 0.02, 0.031, 0.045, 0.09, 0.14, 0.31,
    #          0.52, 0.61, 0.77, 0.83, 0.91, 0.98)
    #   local_fdr_correction_ref(p, null_proportion = 1.0)
    res = local_fdr_correction(np.asarray(pvals), null_proportion=null_proportion)
    assert_allclose(res.fdr, expected_fdr, rtol=0, atol=1e-10)
    assert_allclose(res.lfdr, expected_lfdr, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "pvals, null_proportion, expected_fdr, expected_lfdr",
    [
        # two zeros, sorted, with ties among the positive p-values
        (
            [0, 0, 0.001, 0.02, 0.02, 0.15, 0.4, 0.4, 0.8, 0.95],
            0.9,
            [0, 0, 0.0030000000000000005, 0.036000000000000004,
             0.036000000000000004, 0.22401746724890831, 0.45000000000000001,
             0.45000000000000001, 0.7615384615384615, 0.85499999999999998],
            [0, 0, 0.0090000000000000028, 0.085499999999999993,
             0.085499999999999993, 1, 1, 1, 1, 1],
        ),
        # one zero, unsorted
        (
            [0.3, 0, 0.012, 0.6, 0.002, 0.25, 0.9],
            1.0,
            [0.42000000000000004, 0, 0.028000000000000001,
             0.70000000000000007, 0.0070000000000000001,
             0.37611940298507462, 0.90000000000000002],
            [1, 0, 0.070000000000000007, 1, 0.014000000000000002, 1, 1],
        ),
    ],
)
def test_local_fdr_correction_zero_pvalues(
    pvals, null_proportion, expected_fdr, expected_lfdr
):
    # p-values of 0 are an atom of the empirical cdf with fdr = lfdr = 0, and
    # the majorant starts at the mass of the atom, as fdrtool's grenander
    # (R 4.6.2, fdrtool 1.2.18), whose x.knots start at (0, F(0)):
    #
    #   library(fdrtool)
    #   options(digits = 17)
    #   ref <- function(pvals, null_proportion = 1.0) {
    #     g <- grenander(ecdf(pvals), type = "decreasing")
    #     knots <- g$x.knots
    #     heights <- g$F.knots
    #     lcm_cdf <- approx(knots, heights, xout = pvals, rule = 2,
    #                       ties = "ordered")$y
    #     slope_at <- function(p) {
    #       if (p == 0) return(Inf)
    #       j <- which(knots >= p)[1]
    #       (heights[j] - heights[j - 1]) / (knots[j] - knots[j - 1])
    #     }
    #     slopes <- vapply(pvals, slope_at, numeric(1))
    #     list(fdr = pmin(1, null_proportion * pvals / lcm_cdf),
    #          lfdr = pmin(1, null_proportion / slopes))
    #   }
    #   ref(c(0, 0, 0.001, 0.02, 0.02, 0.15, 0.4, 0.4, 0.8, 0.95), 0.9)
    #   ref(c(0.3, 0, 0.012, 0.6, 0.002, 0.25, 0.9))
    res = local_fdr_correction(pvals, null_proportion=null_proportion)
    assert_allclose(res.fdr, expected_fdr, rtol=0, atol=1e-10)
    assert_allclose(res.lfdr, expected_lfdr, rtol=0, atol=1e-10)

    # the density of the positive p-values is that of the positive p-values
    # alone times their share, so their lfdr is the lfdr of the positive
    # p-values alone with null_proportion scaled by the inverse share
    pvals = np.asarray(pvals)
    pos = pvals > 0
    share = pos.mean()
    res_pos = local_fdr_correction(pvals[pos], null_proportion=null_proportion / share)
    assert_allclose(res.lfdr[pos], res_pos.lfdr, rtol=1e-12)


def test_multipletests_lfdr_zero_pvalue():
    # the second case of test_local_fdr_correction_zero_pvalues
    pvals = [0.3, 0, 0.012, 0.6, 0.002, 0.25, 0.9]
    expected = [1, 0, 0.070000000000000007, 1, 0.014000000000000002, 1, 1]
    reject, lfdr = multipletests(pvals, alpha=0.05, method="lfdr")[:2]
    assert_allclose(lfdr, expected, rtol=0, atol=1e-10)
    assert_equal(reject, [False, True, False, False, True, False, False])


def test_local_fdr_correction_all_zero_pvalues():
    res = local_fdr_correction([0.0, 0.0, 0.0])
    assert_equal(res.fdr, np.zeros(3))
    assert_equal(res.lfdr, np.zeros(3))


class TestMultiTests2(CheckMultiTestsMixin):
    # case: all hypothesis rejected (except 'b' and 's'
    @classmethod
    def setup_class(cls):
        cls.methods = ["b", "s", "sh", "hs", "h", "fdr_i", "fdr_n"]
        cls.alpha = 0.05
        cls.res2 = res_multtest2


class TestMultiTests3(CheckMultiTestsMixin):
    @classmethod
    def setup_class(cls):
        cls.methods = ["b", "s", "sh", "hs", "h", "fdr_i", "fdr_n",
                       "fdr_tsbh"]
        cls.alpha = 0.05
        cls.res2 = res0_large


class TestMultiTests4(CheckMultiTestsMixin):
    # in simulations, all two stage fdr, fdr_tsbky, fdr_tsbh, fdr_gbs, have in
    # some cases (cases with large Alternative) an FDR that looks too large
    # this is the first case # rejected = 12, DGP : has 10 false
    @classmethod
    def setup_class(cls):
        cls.methods = ["b", "s", "sh", "hs", "h", "fdr_i", "fdr_n",
                       "fdr_tsbh"]
        cls.alpha = 0.05
        cls.res2 = res_multtest3


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1])
@pytest.mark.parametrize("method", ["b", "s", "sh", "hs", "h", "hommel",
                                    "fdr_i", "fdr_n", "fdr_tsbky",
                                    "fdr_tsbh", "fdr_gbs"])
@pytest.mark.parametrize("ii", list(range(11)))
def test_pvalcorrection_reject(alpha, method, ii):
    # consistency test for reject boolean and pvalscorr

    pval1 = np.hstack((np.linspace(0.0001, 0.0100, ii),
                       np.linspace(0.05001, 0.11, 10 - ii)))
    # using .05001 instead of 0.05 to avoid edge case issue #768
    reject, pvalscorr = multipletests(pval1, alpha=alpha,
                                      method=method)[:2]

    msg = f"case {method} {alpha:3.2f} rejected:{reject.sum():d}\npval_raw={pval1!r}\npvalscorr={pvalscorr!r}"
    assert_equal(reject, pvalscorr <= alpha, err_msg=msg)


def test_hommel():
    # tested against R stats p_adjust(pval0, method='hommel')
    pval0 = np.array([
        0.00116,  0.00924,  0.01075,  0.01437,  0.01784,  0.01918,
        0.02751,  0.02871,  0.03054,  0.03246,  0.04259,  0.06879,
        0.0691,   0.08081,  0.08593,  0.08993,  0.09386,  0.09412,
        0.09718,  0.09758,  0.09781,  0.09788,  0.13282,  0.20191,
        0.21757,  0.24031,  0.26061,  0.26762,  0.29474,  0.32901,
        0.41386,  0.51479,  0.52461,  0.53389,  0.56276,  0.62967,
        0.72178,  0.73403,  0.87182,  0.95384])

    result_ho = np.array([
        0.0464,              0.25872,             0.29025,
        0.3495714285714286,  0.41032,             0.44114,
        0.57771,             0.60291,             0.618954,
        0.6492,              0.7402725000000001,  0.86749,
        0.86749,             0.8889100000000001,  0.8971477777777778,
        0.8993,              0.9175374999999999,  0.9175374999999999,
        0.9175374999999999,  0.9175374999999999,  0.9175374999999999,
        0.9175374999999999,  0.95384,             0.9538400000000001,
        0.9538400000000001,  0.9538400000000001,  0.9538400000000001,
        0.9538400000000001,  0.9538400000000001,  0.9538400000000001,
        0.9538400000000001,  0.9538400000000001,  0.9538400000000001,
        0.9538400000000001,  0.9538400000000001,  0.9538400000000001,
        0.9538400000000001,  0.9538400000000001,  0.9538400000000001,
        0.9538400000000001])

    rej, pvalscorr, _, _ = multipletests(pval0, alpha=0.1, method="ho")
    assert_almost_equal(pvalscorr, result_ho, 15)
    assert_equal(rej, result_ho < 0.1)


def test_fdr_bky():
    # test for fdrcorrection_twostage
    # example from BKY
    pvals = [
        0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459,
        0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.000]

    # no test for corrected p-values, but they are inherited
    # same number of rejection as in BKY paper:
    # single step-up:4, two-stage:8, iterated two-step:9
    # also alpha_star is the same as theirs for TST

    # alpha_star for stage 2
    res_tst = fdrcorrection_twostage(pvals, alpha=0.05)
    assert_almost_equal([0.047619, 0.0649], res_tst[-1][:2], 3)
    assert_equal(8, res_tst[0].sum())

    # reference number from Prism, see #8619
    res2 = np.array([
        0.0012, 0.0023, 0.0073, 0.0274, 0.0464, 0.0492, 0.0492, 0.0497,
        0.0589, 0.3742, 0.4475, 0.5505, 0.5800, 0.6262, 0.77
        ])
    assert_allclose(res_tst[1], res2, atol=6e-5)

    # issue #8619, problems if no or all rejected, ordering
    pvals = np.array([0.2, 0.8, 0.3, 0.5, 1])
    res1 = fdrcorrection_twostage(pvals, alpha=0.05, method="bky")
    res2 = multipletests(pvals, alpha=0.05, method="fdr_tsbky")
    assert_equal(res1[0], res2[0])
    assert_allclose(res1[1], res2[1], atol=6e-5)
    # confirmed with Prism
    res_pv = np.array([0.7875, 1., 0.7875, 0.875 , 1.])
    assert_allclose(res1[1], res_pv, atol=6e-5)


@pytest.mark.parametrize("method", ["bky", "bh"])
@pytest.mark.parametrize(
    "maxiter, equivalent, n_reject",
    [(True, -1, 9), (np.True_, -1, 9), (False, 1, 8), (np.False_, 1, 8)],
)
def test_fdr_twostage_bool_maxiter(method, maxiter, equivalent, n_reject):
    # As documented, maxiter=True is full iteration and maxiter=False the
    # two-stage method. They were used as the integers 1 (two-stage) and
    # 0 (one stage). BKY example: 8 rejections in two stages, 9 iterated.
    pvals = [
        0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459,
        0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.000]
    res = fdrcorrection_twostage(pvals, alpha=0.05, method=method, maxiter=maxiter)
    expected = fdrcorrection_twostage(
        pvals, alpha=0.05, method=method, maxiter=equivalent
    )
    assert res[0].sum() == n_reject
    assert_equal(res[0], expected[0])
    assert_allclose(res[1], expected[1], rtol=1e-13)
    assert res[2] == expected[2]
    assert_allclose(res[3], expected[3], rtol=1e-13)
    mt = multipletests(pvals, alpha=0.05, method=f"fdr_ts{method}", maxiter=maxiter)
    assert_equal(mt[0], expected[0])
    assert_allclose(mt[1], expected[1], rtol=1e-13)


def test_fdr_twostage():
    # test for iteration in fdrcorrection_twostage, new maxiter
    # example from BKY
    pvals = [
        0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459,
        0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.000]
    n = len(pvals)

    # bh twostage fdr
    k = 0
    # same pvalues as one-stage fdr
    res0 = multipletests(pvals, alpha=0.05, method="fdr_bh")
    res1 = fdrcorrection_twostage(pvals, alpha=0.05, method="bh", maxiter=k,
                                  iter=None)
    res2 = multipletests(pvals, alpha=0.05, method="fdr_tsbh", maxiter=k)
    assert_allclose(res1[1], res0[1])
    assert_allclose(res2[1], res1[1])

    k = 1
    # pvalues corrected by first stage number of rejections
    res0 = multipletests(pvals, alpha=0.05, method="fdr_bh")
    res1 = fdrcorrection_twostage(pvals, alpha=0.05, method="bh", maxiter=k,
                                  iter=None)
    res2 = multipletests(pvals, alpha=0.05, method="fdr_tsbh", maxiter=k)
    res3 = multipletests(pvals, alpha=0.05, method="fdr_tsbh")
    assert_allclose(res1[1], res0[1] * (1 - res0[0].sum() / n))
    assert_allclose(res2[1], res1[1])
    assert_allclose(res3[1], res1[1])  # check default maxiter

    # bky has an extra factor 1+alpha in fdr twostage independent of iter
    fact = 1 + 0.05
    k = 0
    # same pvalues as one-stage fdr
    res0 = multipletests(pvals, alpha=0.05, method="fdr_bh")
    res1 = fdrcorrection_twostage(pvals, alpha=0.05, method="bky", maxiter=k,
                                  iter=None)
    res2 = multipletests(pvals, alpha=0.05, method="fdr_tsbky", maxiter=k)
    assert_allclose(res1[1], np.clip(res0[1] * fact, 0, 1))
    assert_allclose(res2[1], res1[1])

    k = 1
    # pvalues corrected by first stage number of rejections
    res0 = multipletests(pvals, alpha=0.05, method="fdr_bh")
    res1 = fdrcorrection_twostage(pvals, alpha=0.05, method="bky", maxiter=k,
                                  iter=None)
    res2 = multipletests(pvals, alpha=0.05, method="fdr_tsbky", maxiter=k)
    res3 = multipletests(pvals, alpha=0.05, method="fdr_tsbky")
    assert_allclose(res1[1], res0[1] * (1 - res0[0].sum() / n) * fact)
    assert_allclose(res2[1], res1[1])
    assert_allclose(res3[1], res1[1])  # check default maxiter


@pytest.mark.parametrize("maxiter", [-1, None, 2, 15])
@pytest.mark.parametrize("method", ["bky", "bh"])
def test_fdr_twostage_iterated(maxiter, method):
    # Example from BKY: the iterated two-stage procedure rejects 9
    # hypotheses, after 4 in the first and 8 in the second stage. The
    # iteration stops when the number of rejections does not change, so
    # maxiter >= 3, -1 and None (all len(pvals)) give the same result.
    pvals = np.array([
        0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459,
        0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.000])
    alpha = 0.05
    reject, pvals_corr, m0, alpha_stages = fdrcorrection_twostage(
        pvals, alpha=alpha, method=method, maxiter=maxiter
    )
    assert_equal(reject, np.arange(15) < 9)
    assert m0 == 6
    # alpha_star = alpha' * m / (m - r) with the rejections r of the stage
    # before; maxiter=2 stops after the stage that gives r = 9
    fact = 1 + alpha if method == "bky" else 1.0
    alpha_prime = alpha / fact
    n_stages = 3 if maxiter == 2 else 4
    expected = alpha_prime * 15 / (15 - np.array([0, 4, 8, 9]))
    assert_allclose(alpha_stages, expected[:n_stages], rtol=1e-12)
    # the corrected p-values are the BH p-values scaled by the estimated
    # fraction of true hypotheses of the last stage, m0 / m
    m0_last = 15 - (8 if maxiter == 2 else 9)
    bh = multipletests(pvals, method="fdr_bh")[1]
    expected = np.minimum(bh * m0_last / 15 * fact, 1)
    assert_allclose(pvals_corr, expected, rtol=1e-12)
    res = multipletests(pvals, alpha=alpha, method=f"fdr_ts{method}", maxiter=maxiter)
    assert_equal(res[0], reject)
    assert_allclose(res[1], pvals_corr, rtol=1e-12)


@pytest.mark.parametrize("maxiter", [-1, None, True, 2, 3])
@pytest.mark.parametrize("method, fact", [("bky", 1.05), ("bh", 1.0)])
def test_fdr_twostage_iterated_all_rejected(method, fact, maxiter):
    # The first stage rejects 19 hypotheses, so that one true hypothesis is
    # estimated, and the second stage rejects all 20. The iteration ran one
    # more stage, without true hypotheses, and all corrected p-values were 0.
    pvals = np.r_[np.linspace(1e-5, 2e-3, 19), 0.6]
    alpha = 0.05
    reject, pvals_corr, m0, alpha_stages = fdrcorrection_twostage(
        pvals, alpha=alpha, method=method, maxiter=maxiter
    )
    assert reject.all()
    assert m0 == 0
    alpha_prime = alpha / fact
    assert_allclose(alpha_stages, [alpha_prime, alpha_prime * 20], rtol=1e-12)
    # R: p.adjust(p, "BH") * 1 / 20 for the first, 19th and 20th p-value,
    # the same as multtest::mt.rawp2adjp(p, proc="TSBH", alpha=0.05).
    # "bky" has the additional factor 1 + alpha.
    expected = np.array([1e-5, 1.052631578947e-4, 0.03]) * fact
    assert_allclose(pvals_corr[[0, 18, 19]], expected, rtol=1e-10)
    res = multipletests(pvals, alpha=alpha, method=f"fdr_ts{method}", maxiter=maxiter)
    assert res[0].all()
    assert_allclose(res[1], pvals_corr, rtol=1e-12)


def test_fdr_twostage_iter_removed():
    with pytest.raises(TypeError, match="iter keyword is not longer allowed"):
        fdrcorrection_twostage(np.array([0.01, 0.2]), iter=True)


@pytest.mark.parametrize("func", [fdrcorrection, fdrcorrection_twostage])
def test_fdr_is_sorted_not_bool_deprecated(func):
    pvals = np.array([0.5, 0.01, 0.2])
    with pytest.warns(FutureWarning, match="is_sorted"):
        res = func(pvals, is_sorted="no")
    # converted as before, "no" is True
    assert_allclose(res[1], func(pvals, is_sorted=True)[1], rtol=1e-13)


def test_fdrcorrection_invalid_method_raises():
    pvals = np.array([0.01, 0.02, 0.3, 0.04, 0.5])
    with pytest.raises(ValueError, match="method"):
        fdrcorrection(pvals, method="not-a-method")
    with pytest.raises(ValueError, match="method"):
        fdrcorrection_twostage(pvals, method="not-a-method")


@pytest.mark.parametrize("shape", [(3, 3), (9, 1), (1, 9)])
def test_fdrcorrection_pvals_not_1d_raises(shape):
    # fdrcorrection checked the dimension with an assert, which python -O
    # removes; fdrcorrection_twostage calls fdrcorrection. multipletests
    # validates pvals with array_like since #11411.
    pvals = np.linspace(0.01, 0.9, 9).reshape(shape)
    with pytest.raises(ValueError, match="pvals must be 1-dimensional"):
        fdrcorrection(pvals)
    with pytest.raises(ValueError, match="pvals must be 1-dimensional"):
        fdrcorrection_twostage(pvals)


def test_pvals_scalar():
    # a scalar is one p-value in multipletests, fdrcorrection requires 1-d
    res = multipletests(0.02, method="b")
    assert_equal(res[0], [True])
    assert_allclose(res[1], [0.02], rtol=1e-12)
    with pytest.raises(ValueError, match="pvals must be 1-dimensional"):
        fdrcorrection(0.02)


@pytest.mark.parametrize("method", sorted(multitest_methods_names))
def test_issorted(method):
    # test that is_sorted keyword works correctly
    # the fdrcorrection functions are tested indirectly

    # data generated as random numbers np.random.beta(0.2, 0.5, size=10)
    pvals = np.array([31, 9958111, 7430818, 8653643, 9892855, 876, 2651691,
                      145836, 9931, 6174747]) * 1e-7
    sortind = np.argsort(pvals)
    sortrevind = sortind.argsort()
    pvals_sorted = pvals[sortind]

    res1 = multipletests(pvals, method=method, is_sorted=False)
    res2 = multipletests(pvals_sorted, method=method, is_sorted=True)
    assert_equal(res2[0][sortrevind], res1[0])
    assert_allclose(res2[0][sortrevind], res1[0], rtol=1e-10)


@pytest.mark.parametrize("method", sorted(multitest_methods_names))
def test_floating_precision(method):
    # issue #7465
    pvals = np.full(6000, 0.99)
    pvals[0] = 1.138569e-56
    assert multipletests(pvals, method=method)[1][0] > 1e-60


@pytest.mark.parametrize("method", sorted(multitest_methods_names))
def test_pvalue_one_no_warning(method):
    # A p-value of exactly 1 warned "divide by zero" for the Sidak and
    # Holm-Sidak methods (and GBS, fixed in #11383), although the corrected
    # p-values are right
    pvals = np.array([0.3, 0.01, 1.0, 0.04])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reject, pvals_corrected = multipletests(pvals, method=method)[:2]
    assert not reject[2]
    p_sorted = np.sort(pvals)
    m = len(pvals)
    if method == "s":
        expected = 1 - (1 - pvals) ** m
    elif method == "hs":
        # step-down Sidak, 1 - (1 - p_(i)) ** (m - i + 1), made monotone
        raw = 1 - (1 - p_sorted) ** np.arange(m, 0, -1)
        expected = np.maximum.accumulate(raw)[np.argsort(np.argsort(pvals))]
    elif method == "fdr_gbs":
        i = np.arange(1, m + 1)
        with np.errstate(divide="ignore"):
            q = (m + 1 - i) / i * p_sorted / (1 - p_sorted)
        q = np.minimum.accumulate(np.maximum.accumulate(q)[::-1])[::-1]
        expected = np.minimum(q, 1)[np.argsort(np.argsort(pvals))]
    else:
        return
    assert_allclose(pvals_corrected, expected, rtol=1e-12)
    assert_allclose(pvals_corrected[2], 1.0, rtol=1e-12)


def test_local_fdr():

    # Create a mixed population of Z-scores: 1000 standard normal and
    # 20 uniformly distributed between 3 and 4.
    grid = np.linspace(0.001, 0.999, 1000)
    z0 = norm.ppf(grid)
    z1 = np.linspace(3, 4, 20)
    zs = np.concatenate((z0, z1))

    # Exact local FDR for U(3, 4) component.
    f1 = np.exp(-z1**2 / 2) / np.sqrt(2*np.pi)
    r = len(z1) / float(len(z0) + len(z1))
    f1 /= (1 - r) * f1 + r

    for alpha in None, 0, 1e-8:
        if alpha is None:
            fdr = local_fdr(zs)
        else:
            fdr = local_fdr(zs, alpha=alpha)
        fdr1 = fdr[len(z0):]
        assert_allclose(f1, fdr1, rtol=0.05, atol=0.1)


def test_local_fdr_null_pdf():
    grid = np.linspace(0.001, 0.999, 1000)
    zs = np.concatenate((norm.ppf(grid), np.linspace(3, 4, 20)))
    fdr = local_fdr(zs)
    # the standard normal null density is the default
    assert_allclose(local_fdr(zs, null_pdf=norm.pdf), fdr, rtol=1e-12)
    # the fdr is proportional to the null density where it is not clipped
    null_pdf = norm(loc=0.2, scale=1.1).pdf
    fdr_shift = local_fdr(zs, null_pdf=null_pdf, null_proportion=0.5)
    ratio = 0.5 * null_pdf(zs) / norm.pdf(zs)
    keep = (fdr < 1) & (fdr * ratio < 1) & (fdr > 0)
    assert keep.sum() > 200
    assert_allclose(fdr_shift[keep], fdr[keep] * ratio[keep], rtol=1e-10)


# R locfdr and mgcv, see results/generate_results_multitest.R
@pytest.mark.parametrize(
    "deg, nbins, alpha", [(7, 30, 0), (5, 30, 0), (7, 60, 0), (7, 30, 0.1), (7, 30, 1)]
)
def test_local_fdr_density_r(deg, nbins, alpha):
    results = Path(__file__).parent / "results"
    zscores = pd.read_csv(results / "local_fdr_zscores.csv")["z"].to_numpy()
    res = pd.read_csv(results / "local_fdr_density_r.csv")
    res = res[(res["deg"] == deg) & (res["nbins"] == nbins) & (res["alpha"] == alpha)]
    assert len(res) == nbins - 1

    fdr = local_fdr(zscores, null_proportion=0.5, deg=deg, nbins=nbins, alpha=alpha)
    # not clipped, so that this is the estimated marginal density
    assert fdr.max() < 1
    density = 0.5 * norm.pdf(zscores) / fdr
    # R has the density at the bin centers. Its logarithm is a polynomial of
    # degree deg, which the values at the z-scores determine.
    z, idx = np.unique(zscores, return_index=True)
    log_density = np.polynomial.Polynomial.fit(z, np.log(density[idx]), deg)
    # the iterations of the regularized fit stop earlier
    rtol = 1e-7 if alpha == 0 else 2e-5
    assert_allclose(np.exp(log_density(res["x"])), res["f"], rtol=rtol)


@pytest.mark.parametrize(
    "bounds, estimate, expected",
    [
        # mean, sd and null proportion, R locfdr locmle
        ((-1, 1), "msp", [0.08302963481143821, 0.96382250389285895, 0.81577446360129147]),
        ((-1, 1.5), "msp", [0.06447704889359272, 0.90500442019906380, 0.77982901429084006]),
        # locfdr has no restricted estimates, these maximize the same likelihood
        # with nlminb of R
        ((-1, 1), "ms", [0.1395651391590375, 1.2500835267597128, 1]),
        ((-1, 1), "mp", [0.08844782045312705, 1, 0.83725150290200667]),
        ((-1, 1), "sp", [0, 0.9674161435600012, 0.8157834198632418]),
        ((-1, 1), "m", [0.4421777090676653, 1, 1]),
        ((-1, 1), "s", [0, 1.257890152819023, 1]),
        ((-1, 1), "p", [0, 1, 0.8349333750551717]),
    ],
)
def test_null_distribution_r(bounds, estimate, expected):
    # see results/generate_results_multitest.R
    path = Path(__file__).parent / "results" / "local_fdr_zscores.csv"
    res = NullDistribution(
        pd.read_csv(path)["z"],
        *bounds,
        estimate_mean="m" in estimate,
        estimate_scale="s" in estimate,
        estimate_null_proportion="p" in estimate,
    )
    # Nelder-Mead stops when the parameters change by less than 1e-4
    actual = [res.mean, res.sd, res.null_proportion]
    assert_allclose(actual, expected, rtol=0, atol=5e-5)


def test_null_distribution():

    # Create a mixed population of Z-scores: 1000 standard normal and
    # 20 uniformly distributed between 3 and 4.
    grid = np.linspace(0.001, 0.999, 1000)
    z0 = norm.ppf(grid)
    z1 = np.linspace(3, 4, 20)
    zs = np.concatenate((z0, z1))
    emp_null = NullDistribution(zs, estimate_null_proportion=True)

    assert_allclose(emp_null.mean, 0, atol=1e-5, rtol=1e-5)
    assert_allclose(emp_null.sd, 1, atol=1e-5, rtol=1e-2)
    assert_allclose(emp_null.null_proportion, 0.98, atol=1e-5, rtol=1e-2)

    # consistency check
    assert_allclose(emp_null.pdf(np.r_[-1, 0, 1]),
                    norm.pdf(np.r_[-1, 0, 1],
                             loc=emp_null.mean, scale=emp_null.sd),
                    rtol=1e-13)


@pytest.mark.parametrize("estimate_prob", [True, False])
@pytest.mark.parametrize("estimate_scale", [True, False])
@pytest.mark.parametrize("estimate_mean", [True, False])
def test_null_constrained(estimate_mean, estimate_scale, estimate_prob):

    # Create a mixed population of Z-scores: 1000 standard normal and
    # 20 uniformly distributed between 3 and 4.
    grid = np.linspace(0.001, 0.999, 1000)
    z0 = norm.ppf(grid)
    z1 = np.linspace(3, 4, 20)
    zs = np.concatenate((z0, z1))

    emp_null = NullDistribution(zs, estimate_mean=estimate_mean,
                                estimate_scale=estimate_scale,
                                estimate_null_proportion=estimate_prob)

    if not estimate_mean:
        assert_allclose(emp_null.mean, 0, atol=1e-5, rtol=1e-5)
    if not estimate_scale:
        assert_allclose(emp_null.sd, 1, atol=1e-5, rtol=1e-2)
    if not estimate_prob:
        assert_allclose(emp_null.null_proportion, 1, atol=1e-5, rtol=1e-2)

    # consistency check
    assert_allclose(emp_null.pdf(np.r_[-1, 0, 1]),
                    norm.pdf(np.r_[-1, 0, 1], loc=emp_null.mean,
                             scale=emp_null.sd),
                    rtol=1e-13)


def test_null_distribution_empty_null_region():
    zs = np.array([1.5, 2.0, -3.0, 4.0])
    with pytest.raises(RuntimeError, match="No Z-scores fall between"):
        NullDistribution(zs)
    with pytest.raises(RuntimeError, match="No Z-scores fall between"):
        NullDistribution(zs, null_lb=-2.5, null_ub=1.0)


@pytest.mark.parametrize(
    "flag", ["estimate_mean", "estimate_scale", "estimate_null_proportion"]
)
def test_null_distribution_flag_not_bool_deprecated(flag):
    zs = norm.ppf(np.linspace(0.001, 0.999, 500))
    with pytest.warns(FutureWarning, match=flag):
        res = NullDistribution(zs, **{flag: "no"})
    expected = NullDistribution(zs, **{flag: True})
    assert_allclose(
        [res.mean, res.sd, res.null_proportion],
        [expected.mean, expected.sd, expected.null_proportion],
        rtol=1e-13,
    )


def test_null_distribution_pdf_array_like():
    zs = norm.ppf(np.linspace(0.001, 0.999, 500))
    emp_null = NullDistribution(zs)
    points = [-1.0, 0.0, 0.5]
    expected = norm.pdf(points, loc=emp_null.mean, scale=emp_null.sd)
    assert_allclose(emp_null.pdf(points), expected, rtol=1e-13)
    assert_allclose(emp_null.pdf(0.5), expected[-1], rtol=1e-13)


@pytest.mark.parametrize("method", sorted(multitest_methods_names))
def test_multipletests_empty(method):
    # An empty p-value array used to raise "float division by zero" for every
    # method, because the corrected alphas are computed from 1 / ntests before
    # the method is dispatched. fdrcorrection already accepted an empty input.
    reject, pvals_corrected, alphac_sidak, alphac_bonf = multipletests(
        [], method=method
    )

    assert reject.shape == (0,)
    assert pvals_corrected.shape == (0,)
    # the corrected alphas are undefined when there is nothing to correct
    assert np.isnan(alphac_sidak)
    assert np.isnan(alphac_bonf)


def test_multipletests_rejects_out_of_range_pvals():
    # out-of-range p-values used to pass through and produce out-of-range
    # adjusted p-values (a negative one under Bonferroni)
    with pytest.raises(ValueError, match=r"range \[0, 1\]; got \[-0.1, 1.5\]"):
        multipletests(np.array([1.5, -0.1]), method="bonferroni")
    # NaN keeps the previous pass-through behavior
    res = multipletests(np.array([0.5, np.nan]), method="bonferroni")
    assert np.isnan(res[1][-1])


_PVALS_ARGS = np.array([0.04, 0.001, 0.2, 0.03, 0.5])


@pytest.mark.parametrize("method", sorted(multitest_alias))
def test_multipletests_method_aliases(method):
    # all aliases, in any case, give the result of the formal name
    expected = multipletests(_PVALS_ARGS, method=multitest_alias[method])
    res = multipletests(_PVALS_ARGS, method=method.upper())
    for r, e in zip(res, expected, strict=True):
        assert_allclose(r, e, rtol=1e-13)


@pytest.mark.parametrize("method", ["foo", "", "fdr", "bonferroni "])
def test_multipletests_method_unknown(method):
    with pytest.raises(ValueError, match="method must be one of"):
        multipletests(_PVALS_ARGS, method=method)


@pytest.mark.parametrize("method", [None, 5, ["b"], b"b"])
def test_multipletests_method_not_string(method):
    with pytest.raises(TypeError, match="method must be a string"):
        multipletests(_PVALS_ARGS, method=method)


@pytest.mark.parametrize(
    "pvals, exc, match",
    [
        (np.array([[0.1, 0.2], [0.3, 0.4]]), ValueError, "pvals is required"),
        (np.array([[0.1, 0.2, 0.3]]), ValueError, "pvals is required"),
        (np.full((2, 2, 2), 0.1), ValueError, "pvals is required"),
        (["a", "b"], ValueError, "could not convert"),
        (None, TypeError, "pvals must be array_like"),
    ],
)
def test_multipletests_pvals_invalid(pvals, exc, match):
    with pytest.raises(exc, match=match):
        multipletests(pvals)


@pytest.mark.parametrize("kind", ["list", "series", "column", "frame", "int", "0d"])
@pytest.mark.parametrize("method", ["b", "h", "fdr_bh"])
def test_multipletests_pvals_array_like(kind, method):
    pvals = _PVALS_ARGS if kind != "int" else np.array([0, 1, 1, 0, 1])
    if kind == "0d":
        pvals = _PVALS_ARGS[1]
    expected = multipletests(np.atleast_1d(pvals).astype(float), method=method)
    conv = {
        "list": list,
        "series": pd.Series,
        "column": lambda v: np.asarray(v)[:, None],
        "frame": lambda v: pd.DataFrame({"p": v}),
        "int": np.asarray,
        "0d": np.asarray,
    }[kind]
    res = multipletests(conv(pvals), method=method)
    for r, e in zip(res, expected, strict=True):
        assert_allclose(r, e, rtol=1e-13)
    assert res[1].dtype == np.float64


@pytest.mark.parametrize("flag", ["is_sorted", "returnsorted"])
@pytest.mark.parametrize("value", [True, False, 1, 0, np.True_, np.False_])
def test_multipletests_bool_arguments(flag, value):
    pvals = np.sort(_PVALS_ARGS)[::-1]  # not sorted
    sorted_pvals = np.sort(_PVALS_ARGS)
    if flag == "is_sorted":
        pvals = sorted_pvals
    kwargs = {flag: value}
    res = multipletests(pvals, method="holm", **kwargs)
    expected = multipletests(sorted_pvals, method="holm")
    if flag == "returnsorted" and value:
        # the corrected p-values are in the order of the sorted p-values
        assert_allclose(res[1], expected[1], rtol=1e-13)
    elif flag == "returnsorted":
        assert_allclose(res[1], expected[1][::-1], rtol=1e-13)
    else:
        assert_allclose(res[1], expected[1], rtol=1e-13)


@pytest.mark.parametrize("flag", ["is_sorted", "returnsorted"])
@pytest.mark.parametrize("value", ["no", None, 2.0])
def test_multipletests_bool_arguments_not_bool_warns(flag, value):
    # these used to be converted by truth value, "no" and 2.0 were True
    kwargs = {flag: value}
    expected = multipletests(np.sort(_PVALS_ARGS), **{flag: bool(value)})
    with pytest.warns(FutureWarning, match=flag):
        res = multipletests(np.sort(_PVALS_ARGS), **kwargs)
    assert_allclose(res[1], expected[1], rtol=1e-13)


@pytest.mark.parametrize("flag", ["is_sorted", "returnsorted"])
def test_multipletests_bool_arguments_invalid(flag):
    with pytest.raises(TypeError, match=flag):
        multipletests(_PVALS_ARGS, **{flag: np.array([True, False])})


@pytest.mark.parametrize("alpha", ["a", None, [0.1, 0.2], (0.1,)])
def test_multipletests_alpha_not_float(alpha):
    with pytest.raises(TypeError, match="alpha must be float_like"):
        multipletests(_PVALS_ARGS, alpha=alpha)


_NAN_PVALS = np.array([0.01, 0.2, np.nan, 0.03, 0.5])


@pytest.mark.parametrize("method", sorted(multitest_methods_names))
def test_multipletests_nan_pvalues(method):
    # NaN p-values are not rejected by the validation. This pins the current
    # behavior, which is not designed: the NaN is counted as a test and its
    # corrected p-value is NaN and not rejected; the other corrected p-values
    # are NaN as well, except for the methods that work on one p-value at a
    # time after the sorting.
    reject, corrected, _, _ = multipletests(_NAN_PVALS, method=method)
    assert reject.dtype == bool
    assert not reject[2]
    assert np.isnan(corrected[2])
    others = np.delete(corrected, 2)
    if method in ("b", "s", "h", "hs", "lfdr"):
        # same as a p-value of 1 in the place of the NaN, which is sorted last
        filled = np.where(np.isnan(_NAN_PVALS), 1.0, _NAN_PVALS)
        ref = multipletests(filled, method=method)
        assert np.isfinite(others).all()
        assert_allclose(others, np.delete(ref[1], 2), rtol=1e-12)
        assert_equal(reject, np.where(np.isnan(_NAN_PVALS), False, ref[0]))
    else:
        assert np.isnan(others).all()


def test_multipletests_nan_pvalues_sorted():
    # is_sorted=True with the NaN at the end: the same as the NaN sorted last
    sorted_p = np.array([0.01, 0.03, 0.2, 0.5, np.nan])
    res = multipletests(sorted_p, method="b", is_sorted=True)
    assert_allclose(res[1][:4], [0.05, 0.15, 1.0, 1.0], rtol=1e-13)
    assert np.isnan(res[1][4])


def test_multitest_alpha_range():
    # an out-of-range alpha silently flipped the reject decisions
    match = "alpha must be in the range"
    pvals = np.array([0.1, 0.2])
    for alpha in (-0.5, 0, 1, 1.5):
        with pytest.raises(ValueError, match=match):
            multipletests(pvals, alpha=alpha)
        with pytest.raises(ValueError, match=match):
            fdrcorrection_twostage(pvals, alpha=alpha)
    # fdrcorrection itself also accepts alpha == 1 (reject every p-value);
    # fdrcorrection_twostage relies on that for its capped stage-2 alpha
    with pytest.raises(ValueError, match=match):
        fdrcorrection(pvals, alpha=-0.5)
    with pytest.raises(ValueError, match=match):
        fdrcorrection(pvals, alpha=1.5)
    assert fdrcorrection(pvals, alpha=1.0)[0].all()


def test_fdrcorrection_alpha_zero_deprecated():
    pvals = np.array([0.001, 0.0, 0.04])
    with pytest.warns(FutureWarning, match="alpha=0 in fdrcorrection"):
        reject, corrected = fdrcorrection(pvals, alpha=0)
    assert_equal(reject, [False, True, False])
    assert_allclose(corrected, [0.0015, 0.0, 0.04], rtol=1e-12)


@pytest.mark.parametrize("method", ["hs", "b", "fdr_bh", "fdr_tsbh"])
def test_multipletests_pvalues_above_one_by_rounding(method):
    # exact tests, such as etest_poisson_2indep, can return 1 + 4e-12
    pvals = np.array([0.001, 0.02, 1 + 4e-12, 1.0000000000000044])
    original = pvals.copy()
    res = multipletests(pvals, method=method)
    expected = multipletests(np.array([0.001, 0.02, 1.0, 1.0]), method=method)
    assert_equal(res[0], expected[0])
    assert_allclose(res[1], expected[1], rtol=1e-13)
    assert_equal(pvals, original)
    with pytest.raises(ValueError, match="p-values must be in the range"):
        multipletests([0.001, 1 + 1e-6], method=method)


def test_local_fdr_deg_bool_deprecated():
    zscores = np.random.default_rng(1).standard_normal(200)
    with pytest.warns(FutureWarning, match="deg of type bool"):
        fdr = local_fdr(zscores, deg=True)
    assert_allclose(fdr, local_fdr(zscores, deg=1), rtol=1e-12)


def test_local_fdr_param_validation():
    # a non-positive deg used to leak a bare numpy error from the density
    # fit, and a degenerate nbins crashed inside numpy's histogram
    rs = np.random.RandomState(12345)
    zscores = rs.standard_normal(200)
    with pytest.raises(ValueError, match="deg must be a positive integer"):
        local_fdr(zscores, deg=-1)
    with pytest.raises(ValueError, match="nbins must be a positive integer"):
        local_fdr(zscores, nbins=-5)
    with pytest.raises(ValueError, match="nbins must be a positive integer"):
        local_fdr(zscores, nbins=1)
    # the defaults still produce a full fdr curve
    fdr = local_fdr(zscores)
    assert fdr.shape == (200,)



@pytest.mark.parametrize(
    "method, expected", [("sidak", [True, False, False]),
                         ("holm-sidak", [True, True, False])]
)
def test_sidak_tiny_alpha(method, expected):
    # At this scale alpha is too small to change 1.0 in binary64.
    # To first order the thresholds are alpha / [3, 2, 1] and the
    # quadratic corrections (below 1e-39) cannot alter these decisions.
    alpha = 1e-20
    pvals = [2e-21, 4e-21, 2e-20]
    reject, p_corrected, alpha_sidak, _ = multipletests(
        pvals, alpha=alpha, method=method
    )
    assert_equal(reject, expected)
    assert_equal(reject, p_corrected <= alpha)
    assert_allclose(alpha_sidak, alpha / 3, rtol=1e-15, atol=0)


def test_fdr_gbs_r():
    # R mutoss multiple.down, see results/generate_results_multitest.R
    expected = np.ones(10)
    expected[5:] = [
        0.2582519823821531890,
        0.0005236842002860597,
        0.0405754163069852458,
        0.0012666792288569052,
        0.0405754163069852458,
    ]
    pvals_corrected = multipletests(pval0, method="fdr_gbs")[1]
    assert_allclose(pvals_corrected, expected, rtol=1e-12)
    for alpha, n_reject in [(0.01, 2), (0.03, 2), (0.05, 4), (0.1, 4), (0.4, 5)]:
        assert multipletests(pval0, alpha, method="fdr_gbs")[0].sum() == n_reject


def _fdr_gbs_fraction_oracle(pvals, alpha):
    # Exact decimal inputs, with +infinity representing the ratio at p=1.
    pairs = sorted((Fraction(str(p)), i) for i, p in enumerate(pvals))
    ntests = len(pairs)
    ratios = []
    for ii, (p, _) in enumerate(pairs, 1):
        ratio = inf if p == 1 else Fraction(ntests + 1 - ii, ii) * p / (1 - p)
        ratios.append(ratio)

    ratios_step_up = []
    running_max = -inf
    for ratio in ratios:
        running_max = max(running_max, ratio)
        ratios_step_up.append(running_max)

    adjusted_sorted = []
    running_min = inf
    for ratio in reversed(ratios_step_up):
        running_min = min(running_min, ratio)
        adjusted_sorted.append(running_min)
    adjusted_sorted.reverse()

    adjusted = [None] * ntests
    reject = np.zeros(ntests, dtype=bool)
    for (_, original_index), ratio in zip(pairs, adjusted_sorted, strict=True):
        capped = min(Fraction(1), ratio)
        adjusted[original_index] = capped
        reject[original_index] = capped <= Fraction(str(alpha))
    return reject, adjusted


def test_fdr_gbs_pvalue_one_exact():
    pvals = [0.01, 0.2, 1.0]
    expected = [Fraction(1, 33), Fraction(1, 4), Fraction(1)]
    reject, _ = _fdr_gbs_fraction_oracle(pvals, alpha=0.05)

    result = multipletests(pvals, method="fdr_gbs")
    assert_equal(result[0], [True, False, False])
    assert_equal(result[0], reject)
    assert_allclose(result[1], [float(value) for value in expected], rtol=1e-15, atol=0)


@pytest.mark.parametrize(
    "pvals",
    [
        [0.0],
        [1.0],
        [1.0, 1.0, 1.0],
        [0.001, 0.02, 0.5, 1.0],
        [0.5, 0.01, 1.0, 0.0, 0.2],
        [0.001, 0.02, 0.5, 0.9],
    ],
)
def test_fdr_gbs_fraction_oracle(pvals):
    alpha = 0.05
    expected_reject, expected_adjusted = _fdr_gbs_fraction_oracle(pvals, alpha)
    reject, adjusted, _, _ = multipletests(pvals, alpha=alpha, method="fdr_gbs")

    assert_equal(reject, expected_reject)
    assert_equal(reject, adjusted <= alpha)
    assert_allclose(
        adjusted, [float(value) for value in expected_adjusted], rtol=1e-15, atol=0
    )


def test_fdr_gbs_fraction_oracle_random():
    rng = np.random.default_rng(20261129)
    for _ in range(200):
        ntests = int(rng.integers(0, 30))
        pvals = rng.random(ntests)
        if ntests and rng.random() < 0.5:
            pvals[rng.integers(ntests)] = 1.0
        expected_reject, expected_adjusted = _fdr_gbs_fraction_oracle(pvals, 0.05)
        reject, adjusted, _, _ = multipletests(pvals, method="fdr_gbs")
        assert_equal(reject, expected_reject)
        assert_allclose(
            adjusted,
            [float(value) for value in expected_adjusted],
            rtol=1e-14,
            atol=0,
        )


@pytest.mark.parametrize(
    "pvals, is_sorted, returnsorted, expected_adjusted, expected_reject",
    [
        (
            [0.01, 0.2, 1.0],
            True,
            False,
            [1 / 33, 1 / 4, 1.0],
            [True, False, False],
        ),
        (
            [1.0, 0.2, 0.01],
            False,
            False,
            [1.0, 1 / 4, 1 / 33],
            [False, False, True],
        ),
        (
            [1.0, 0.2, 0.01],
            False,
            True,
            [1 / 33, 1 / 4, 1.0],
            [True, False, False],
        ),
        (
            [0.01, 0.2, 1.0],
            True,
            True,
            [1 / 33, 1 / 4, 1.0],
            [True, False, False],
        ),
    ],
)
def test_fdr_gbs_ordering(
    pvals, is_sorted, returnsorted, expected_adjusted, expected_reject
):
    reject, adjusted, _, _ = multipletests(
        pvals, method="fdr_gbs", is_sorted=is_sorted, returnsorted=returnsorted
    )
    assert_equal(reject, expected_reject)
    assert_allclose(adjusted, expected_adjusted, rtol=1e-15, atol=0)


@pytest.mark.parametrize(
    "alpha, expected_reject",
    [
        (0.01, [False, False, False]),
        (0.03, [False, False, False]),
        (0.031, [True, False, False]),
        (0.05, [True, False, False]),
        (0.25, [True, True, False]),
        (0.9, [True, True, False]),
    ],
)
def test_fdr_gbs_alpha_decisions(alpha, expected_reject):
    reject, adjusted, _, _ = multipletests(
        [0.01, 0.2, 1.0], alpha=alpha, method="fdr_gbs"
    )
    assert_equal(reject, expected_reject)
    assert_equal(reject, adjusted <= alpha)


def test_fdr_gbs_divide_as_error_preserves_results():
    # Portable numerical regression: the valid p=1 limit must not raise even
    # when the caller has requested floating-point divide errors.
    with np.errstate(divide="raise"):
        reject, adjusted, _, _ = multipletests([0.01, 0.2, 1.0], method="fdr_gbs")
    assert_equal(reject, [True, False, False])
    assert_allclose(adjusted, [1 / 33, 1 / 4, 1.0], rtol=1e-15, atol=0)


def test_fdr_gbs_restores_other_error_settings():
    # Only divide is ignored inside fdr_gbs; the caller's invalid setting and
    # all other error settings must be restored when the statement finishes.
    settings = np.geterr().copy()
    with np.errstate(invalid="raise", over="raise", under="raise"):
        multipletests([0.0, 1.0], method="fdr_gbs")
        assert np.geterr()["invalid"] == "raise"
        assert np.geterr()["over"] == "raise"
        assert np.geterr()["under"] == "raise"
    assert np.geterr() == settings


@pytest.mark.skipif(
    PYTHON_IMPL_WASM,
    reason="Pyodide does not reliably expose NumPy floating-point warnings",
)
@pytest.mark.parametrize(
    "pvals, expected_adjusted, expected_reject",
    [
        ([0.01, 0.2, 1.0], [1 / 33, 1 / 4, 1.0], [True, False, False]),
        ([1.0], [1.0], [False]),
        ([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [False, False, False]),
        (
            [0.001, 0.02, 0.5, 1.0],
            [4 / 999, 3 / 98, 2 / 3, 1.0],
            [True, True, False, False],
        ),
    ],
)
def test_fdr_gbs_pvalue_one_no_warning(pvals, expected_adjusted, expected_reject):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        reject, adjusted, _, _ = multipletests(pvals, method="fdr_gbs")
    assert_equal(reject, expected_reject)
    assert_allclose(adjusted, expected_adjusted, rtol=1e-15, atol=0)


def _hommel_reference(pvals_sorted):
    expected = pvals_sorted.copy()
    for m in range(len(pvals_sorted), 1, -1):
        c = np.min(m * pvals_sorted[-m:] / np.arange(1, m + 1.0))
        expected[-m:] = np.maximum(expected[-m:], c)
        expected[:-m] = np.maximum(
            expected[:-m], np.minimum(m * pvals_sorted[:-m], c)
        )
    return expected


@pytest.mark.parametrize(
    "case", ["ties", "linear", "near_linear", "random", "tiny"]
)
def test_hommel_partition_minima(case):
    from statsmodels.stats import multitest

    p = np.random.default_rng(917).random(512)
    if case == "ties":
        p = np.round(p, 2)
    elif case == "linear":
        p = np.arange(1, 513) / 512
    elif case == "near_linear":
        p = np.arange(1, 513) / 512
        p[0] *= 0.999999
    elif case == "tiny":
        p[:4] = [0, 1e-310, 1e-300, 1e-150]
    p.sort()
    expected = _hommel_reference(p)
    fast = multitest._hommel_adjusted(p)
    assert fast is not None
    assert_equal(fast, expected)
    rejected, adjusted, _, _ = multipletests(p, method="ho", is_sorted=True)
    assert_equal(adjusted, expected)
    assert_equal(rejected, expected <= 0.05)


@pytest.mark.parametrize("returnsorted", [False, True])
def test_hommel_fast_path_threshold_sorting_and_alpha(returnsorted, monkeypatch):
    from statsmodels.stats import multitest

    rng = np.random.default_rng(2027)
    calls = []
    orig = multitest._hommel_adjusted

    def spy(pvals):
        res = orig(pvals)
        calls.append((len(pvals), res is not None))
        return res

    monkeypatch.setattr(multitest, "_hommel_adjusted", spy)

    # Below threshold (n=255): fast path is not invoked.
    p_small = np.sort(rng.random(255))
    rej_s, adj_s, _, _ = multipletests(
        p_small, method="hommel", is_sorted=True, returnsorted=returnsorted
    )
    assert calls == []
    assert_equal(adj_s, _hommel_reference(p_small))
    assert_equal(rej_s, adj_s <= 0.05)

    # At threshold (n=256) with shuffled input: fast path succeeds and matches.
    p_unsorted = rng.random(256)
    sort_idx = np.argsort(p_unsorted)
    exp_sorted = _hommel_reference(p_unsorted[sort_idx])
    if returnsorted:
        expected = exp_sorted
    else:
        expected = np.empty_like(exp_sorted)
        expected[sort_idx] = exp_sorted

    mid_alpha = float(exp_sorted[128])
    for alpha in (
        np.nextafter(mid_alpha, 0.0),
        mid_alpha,
        np.nextafter(mid_alpha, 1.0),
    ):
        if not 0.0 < alpha < 1.0:
            continue
        calls.clear()
        rej, adj, _, _ = multipletests(
            p_unsorted,
            alpha=alpha,
            method="hommel",
            is_sorted=False,
            returnsorted=returnsorted,
        )
        assert calls == [(256, True)]
        assert_equal(adj, expected)
        assert_equal(rej, expected <= alpha)


def test_hommel_fallback_guards(monkeypatch):
    from statsmodels.stats import multitest

    rng = np.random.default_rng(73)
    base = np.sort(rng.random(300))

    # 1. Explicit None return from _hommel_adjusted falls back cleanly.
    monkeypatch.setattr(multitest, "_hommel_adjusted", lambda pvals: None)
    rej, adj, _, _ = multipletests(base, method="hommel", is_sorted=True)
    expected = _hommel_reference(base)
    assert_equal(adj, expected)
    assert_equal(rej, expected <= 0.05)
    monkeypatch.undo()

    # 2. Guarded edge inputs bypass fast path and match quadratic reference.
    p_nan = base.copy()
    p_nan[150] = np.nan
    p_neg0 = base.copy()
    p_neg0[0] = -0.0
    p_unsorted_claimed = base.copy()
    p_unsorted_claimed[10], p_unsorted_claimed[20] = (
        p_unsorted_claimed[20],
        p_unsorted_claimed[10],
    )

    calls = []
    orig = multitest._hommel_adjusted

    def spy(pvals):
        calls.append(len(pvals))
        return orig(pvals)

    monkeypatch.setattr(multitest, "_hommel_adjusted", spy)
    for arr in (p_nan, p_neg0, p_unsorted_claimed):
        calls.clear()
        rej, adj, _, _ = multipletests(arr, method="hommel", is_sorted=True)
        assert calls == []
        exp = _hommel_reference(arr)
        assert_equal(adj, exp)
        assert_equal(rej, exp <= 0.05)

    # Underflow sensitivity guard falls back when np.errstate(under="raise").
    calls.clear()
    with np.errstate(under="raise"):
        rej, adj, _, _ = multipletests(base, method="hommel", is_sorted=True)
    assert calls == []
    assert_equal(adj, expected)
    assert_equal(rej, expected <= 0.05)
