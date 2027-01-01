"""

Created on Fri Aug 16 13:41:12 2013

Author: Josef Perktold
"""

from decimal import Decimal
from fractions import Fraction

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest

import statsmodels.stats.oneway as smo
from statsmodels.stats.robust_compare import TrimmedMean, trim_mean, trimboth
from statsmodels.tools.testing import Holder


class Test_Trim:
    # test trim functions
    # taken from scipy and adjusted
    def test_trimboth(self):
        a = np.arange(11)
        a2 = np.arange(24).reshape(6, 4)
        a3 = np.arange(24).reshape(6, 4, order="F")
        assert_equal(trimboth(a, 3 / 11.0), np.arange(3, 8))
        assert_equal(trimboth(a, 0.2), np.array([2, 3, 4, 5, 6, 7, 8]))

        assert_equal(trimboth(a2, 0.2), np.arange(4, 20).reshape(4, 4))
        assert_equal(trimboth(a3, 2 / 6.0), np.array([[2, 8, 14, 20], [3, 9, 15, 21]]))
        with pytest.raises(ValueError):
            trimboth(np.arange(24).reshape(4, 6).T, 4 / 6.0)

    def test_trim_mean(self):
        # a = np.array([4, 8, 2, 0, 9, 5, 10, 1, 7, 3, 6])
        idx = np.array([3, 5, 0, 1, 2, 4])
        a2 = np.arange(24).reshape(6, 4)[idx, :]
        a3 = np.arange(24).reshape(6, 4, order="F")[idx, :]
        assert_equal(trim_mean(a3, 2 / 6.0), np.array([2.5, 8.5, 14.5, 20.5]))
        assert_equal(trim_mean(a2, 2 / 6.0), np.array([10.0, 11.0, 12.0, 13.0]))
        idx4 = np.array([1, 0, 3, 2])
        a4 = np.arange(24).reshape(4, 6)[idx4, :]
        assert_equal(
            trim_mean(a4, 2 / 6.0), np.array([9.0, 10.0, 11.0, 12.0, 13.0, 14.0])
        )
        # shuffled arange(24)
        a = np.array(
            [
                7,
                11,
                12,
                21,
                16,
                6,
                22,
                1,
                5,
                0,
                18,
                10,
                17,
                9,
                19,
                15,
                23,
                20,
                2,
                14,
                4,
                13,
                8,
                3,
            ]
        )
        assert_equal(trim_mean(a, 2 / 6.0), 11.5)
        assert_equal(trim_mean([5, 4, 3, 1, 2, 0], 2 / 6.0), 2.5)

        # check axis argument
        rs = np.random.RandomState(1234)
        a = rs.randint(20, size=(5, 6, 4, 7))
        for axis in [0, 1, 2, 3, -1]:
            res1 = trim_mean(a, 2 / 6.0, axis=axis)
            res2 = trim_mean(np.rollaxis(a, axis), 2 / 6.0)
            assert_equal(res1, res2)

        res1 = trim_mean(a, 2 / 6.0, axis=None)
        res2 = trim_mean(a.ravel(), 2 / 6.0)
        assert_equal(res1, res2)

    def test_negative_proportion_raises(self):
        # a negative proportion sliced from the end, trimboth(a, -0.1)
        # returned only the largest observation and trim_mean its value,
        # TrimmedMean and anova_oneway raised IndexError
        a = np.arange(10.0)
        with pytest.raises(ValueError, match="proportiontocut must be"):
            trimboth(a, -0.1)
        with pytest.raises(ValueError, match="proportiontocut must be"):
            trim_mean(a, -0.1)
        with pytest.raises(ValueError, match="proportiontocut must be"):
            smo.scale_transform(a, center="trimmed", trim_frac=-0.1)
        with pytest.raises(ValueError, match="fraction must be"):
            TrimmedMean(a, -0.1)
        with pytest.raises(ValueError, match="fraction must be"):
            smo.anova_oneway([a, a + 1], trim_frac=-0.1)
        # zero trims nothing
        assert_equal(trimboth(a, 0), a)
        assert_equal(trim_mean(a, 0), 4.5)
        assert_equal(TrimmedMean(a, 0).mean_trimmed, 4.5)

    @pytest.mark.parametrize(
        "frac",
        [0.25, np.float32(0.25), np.float64(0.25), np.array(0.25), Fraction(1, 4)],
        ids=["float", "float32", "float64", "0-d array", "Fraction"],
    )
    def test_fraction_real_number(self, frac):
        # Real numbers, NumPy scalars and 0-d arrays work as the float does:
        # 12 * 0.25 = 3 observations are trimmed at each end
        a = np.arange(12.0)
        assert_allclose(trimboth(a, frac), np.arange(3.0, 9.0), rtol=1e-15)
        assert_allclose(trim_mean(a, frac), 5.5, rtol=1e-15)
        assert_allclose(TrimmedMean(a, frac).mean_trimmed, 5.5, rtol=1e-15)

    def test_fraction_size1_array_deprecated(self):
        # NumPy converted a size-1 array, with its own DeprecationWarning
        a = np.arange(12.0)
        frac = np.array([0.25])
        match = "Passing proportiontocut of type ndarray is deprecated"
        with pytest.warns(FutureWarning, match=match):
            assert_allclose(trimboth(a, frac), np.arange(3.0, 9.0), rtol=1e-15)
        with pytest.warns(FutureWarning, match=match):
            assert_allclose(trim_mean(a, frac), 5.5, rtol=1e-15)
        match = "Passing fraction of type ndarray is deprecated"
        with pytest.warns(FutureWarning, match=match):
            assert_allclose(TrimmedMean(a, frac).mean_trimmed, 5.5, rtol=1e-15)

    @pytest.mark.parametrize(
        "frac, error, match",
        [
            (np.nan, ValueError, "must be non-negative"),
            ("0.25", TypeError, "must be float_like"),
            ([0.25], TypeError, "must be float_like"),
        ],
        ids=["nan", "str", "list"],
    )
    def test_fraction_invalid(self, frac, error, match):
        # nan failed in int(nan * nobs), and a str or list failed in the
        # comparison with 0
        a = np.arange(12.0)
        with pytest.raises(error, match=f"proportiontocut {match}"):
            trimboth(a, frac)
        with pytest.raises(error, match=f"proportiontocut {match}"):
            trim_mean(a, frac)
        with pytest.raises(error, match=f"proportiontocut {match}"):
            smo.scale_transform(a, center="trimmed", trim_frac=frac)
        with pytest.raises(error, match=f"fraction {match}"):
            TrimmedMean(a, frac)
        with pytest.raises(error, match=f"fraction {match}"):
            smo.anova_oneway([a, a + 1], trim_frac=frac)


    @pytest.mark.parametrize(
        "frac, expected",
        [(False, 0), (Decimal("0.25"), 0.25), (Decimal(0), 0)],
        ids=["False", "Decimal", "Decimal zero"],
    )
    def test_fraction_deprecated_type(self, frac, expected):
        a = np.arange(12.0) ** 2
        match = "proportiontocut.* is deprecated"
        with pytest.warns(FutureWarning, match=match):
            assert_equal(trimboth(a, frac), trimboth(a, expected))
        with pytest.warns(FutureWarning, match=match):
            assert_equal(trim_mean(a, frac), trim_mean(a, expected))
        with pytest.warns(FutureWarning, match=match):
            res = smo.scale_transform(a, center="trimmed", trim_frac=frac)
        assert_equal(
            res, smo.scale_transform(a, center="trimmed", trim_frac=expected)
        )
        with pytest.warns(FutureWarning, match="fraction.* is deprecated"):
            tm = TrimmedMean(a, frac)
        assert tm.fraction == expected
        assert_equal(tm.mean_trimmed, TrimmedMean(a, expected).mean_trimmed)

    def test_fraction_decimal_count_unchanged(self):
        # 100 * float(Decimal("0.29")) is below 29, 100 * Decimal("0.29") is 29
        a = np.arange(100.0)
        with pytest.warns(FutureWarning, match="A Decimal proportiontocut"):
            assert trimboth(a, Decimal("0.29")).shape == (42,)
        with pytest.warns(FutureWarning, match="A Decimal fraction"):
            assert TrimmedMean(a, Decimal("0.29")).lowercut == 29

    @pytest.mark.parametrize("frac", [Decimal("-0.1"), Decimal("nan")])
    def test_fraction_decimal_invalid(self, frac):
        a = np.arange(12.0)
        with pytest.raises(TypeError, match="proportiontocut must be float_like"):
            trimboth(a, frac)
        with pytest.raises(TypeError, match="fraction must be float_like"):
            TrimmedMean(a, frac)


class TestTrimmedR1:

    @classmethod
    def setup_class(cls):
        x = np.array(
            [
                77,
                87,
                88,
                114,
                151,
                210,
                219,
                246,
                253,
                262,
                296,
                299,
                306,
                376,
                428,
                515,
                666,
                1310,
                2611,
            ]
        )

        cls.get_results()  # attach k and results
        cls.tm = TrimmedMean(x, cls.k / 19)

    @classmethod
    def get_results(cls):
        cls.k = 1
        # results from R WRS2
        cls.res_basic = np.array(
            [
                342.705882352941,
                92.3342348150314,
                380.157894736842,
                92.9416968861829,
                129679.029239766,
            ]
        )

        # results from R PairedData
        ytt1 = Holder()
        ytt1.statistic = 3.71157981694944
        ytt1.parameter = 16
        ytt1.p_value = 0.00189544440273015
        ytt1.conf_int = np.array([146.966048669017, 538.445716036866])
        ytt1.estimate = 342.705882352941
        ytt1.null_value = 0
        ytt1.alternative = "two.sided"
        ytt1.method = "One sample Yuen test, trim=0.0526315789473684"
        ytt1.data_name = "x"
        cls.ytt1 = ytt1

    def test_basic(self):
        tm = self.tm
        assert_equal(tm.nobs, 19)
        assert_equal(tm.nobs_reduced, 17)
        assert_equal(tm.fraction, self.k / 19)
        assert_equal(tm.data_trimmed.shape[0], tm.nobs_reduced)

        res = [
            tm.mean_trimmed,
            tm.std_mean_trimmed,
            tm.mean_winsorized,
            tm.std_mean_winsorized,
            tm.var_winsorized,
        ]
        assert_allclose(res, self.res_basic, rtol=1e-15)

    def test_inference(self):
        ytt1 = self.ytt1
        tm = self.tm

        ttt = tm.ttest_mean()
        assert_allclose(ttt[0], ytt1.statistic, rtol=1e-13)
        assert_allclose(ttt[1], ytt1.p_value, rtol=1e-13)
        assert_equal(ttt[2], ytt1.parameter)
        assert_allclose(tm.mean_trimmed, ytt1.estimate, rtol=1e-13)

        # regression test for Winsorized t-test,
        # mean, std for it are separately unit tested,
        # df is nobs_reduced-1 in references
        ttw_statistic, ttw_pvalue, tt_w_df = (
            4.090283559190728,
            0.0008537789444194812,
            16,
        )
        ttw = tm.ttest_mean(transform="winsorized")
        assert_allclose(ttw[0], ttw_statistic, rtol=1e-13)
        assert_allclose(ttw[1], ttw_pvalue, rtol=1e-13)
        assert_equal(ttw[2], tt_w_df)

        with pytest.raises(ValueError, match="transform"):
            tm.ttest_mean(transform="not-a-transform")

    # R PairedData::yuen.t.test and WRS2::winmean, winse with pt, see
    # results/generate_results_trimmed_mean.R. The columns are the statistic
    # and the p-value of the trimmed and of the winsorized mean.
    @pytest.mark.parametrize(
        "value, alternative, expected",
        [
            (
                0,
                "two-sided",
                (3.71157981694944, 0.00189544440273015)
                + (4.09028355919073, 0.000853778944419479),
            ),
            (
                0,
                "larger",
                (3.71157981694944, 0.000947722201365075)
                + (4.09028355919073, 0.00042688947220974),
            ),
            (
                0,
                "smaller",
                (3.71157981694944, 0.999052277798635)
                + (4.09028355919073, 0.99957311052779),
            ),
            (
                250,
                "two-sided",
                (1.00402502428979, 0.330310223286993)
                + (1.40042520308441, 0.180479900419477),
            ),
            (
                250,
                "larger",
                (1.00402502428979, 0.165155111643497)
                + (1.40042520308441, 0.0902399502097385),
            ),
            (
                250,
                "smaller",
                (1.00402502428979, 0.834844888356503)
                + (1.40042520308441, 0.909760049790261),
            ),
        ],
    )
    def test_ttest_mean_r(self, value, alternative, expected):
        res_t = self.tm.ttest_mean(value, "trimmed", alternative)
        res_w = self.tm.ttest_mean(value, "winsorized", alternative)
        assert_allclose([*res_t[:2], *res_w[:2]], expected, rtol=1e-12)
        assert_equal([res_t[2], res_w[2]], [16, 16])

    def test_other(self):
        tm = self.tm
        tm2 = tm.reset_fraction(0.0)
        assert_equal(tm2.nobs_reduced, tm2.nobs)

        # 18 observations: trimming 9 at each tail leaves none
        with pytest.raises(ValueError, match="Proportion too big"):
            TrimmedMean(tm.data[:18], 0.5)
        tm3 = TrimmedMean(tm.data[:18], 0.45)
        assert_equal(tm3.nobs_reduced, 2)
        assert_allclose(tm3.mean_trimmed, np.sort(tm.data[:18])[8:10].mean())

    @pytest.mark.parametrize("axis", [0, 1])
    def test_vectorized(self, axis):
        tm = self.tm

        x = tm.data
        x2 = np.column_stack((x, 2 * x))
        if axis == 0:
            tm2d = TrimmedMean(x2, self.k / 19, axis=0)
        else:
            tm2d = TrimmedMean(x2.T, self.k / 19, axis=1)
        t1 = [tm.mean_trimmed, 2 * tm.mean_trimmed]
        assert_allclose(tm2d.mean_trimmed, t1, rtol=1e-13)

        t1 = [tm.var_winsorized, 4 * tm.var_winsorized]
        assert_allclose(tm2d.var_winsorized, t1, rtol=1e-13)

        t1 = [tm.std_mean_trimmed, 2 * tm.std_mean_trimmed]
        assert_allclose(tm2d.std_mean_trimmed, t1, rtol=1e-13)

        t1 = [tm.mean_winsorized, 2 * tm.mean_winsorized]
        assert_allclose(tm2d.mean_winsorized, t1, rtol=1e-13)

        t1 = [tm.std_mean_winsorized, 2 * tm.std_mean_winsorized]
        assert_allclose(tm2d.std_mean_winsorized, t1, rtol=1e-13)

        s2, pv2, df2 = tm2d.ttest_mean()
        s, pv, df = tm.ttest_mean()
        assert_allclose(s2, [s, s], rtol=1e-13)
        assert_allclose(pv2, [pv, pv], rtol=1e-13)
        assert_allclose(df2, df, rtol=1e-13)

        s2, pv2, df2 = tm2d.ttest_mean(transform="winsorized")
        s, pv, df = tm.ttest_mean(transform="winsorized")
        assert_allclose(s2, [s, s], rtol=1e-13)
        assert_allclose(pv2, [pv, pv], rtol=1e-13)
        assert_allclose(df2, df, rtol=1e-13)


def test_scale_transform_invalid_transform_message():
    # the message listed "exp", which is not an option, instead of identity
    from statsmodels.stats.robust_compare import scale_transform

    msg = "transform should be abs, square, identity or a callable"
    with pytest.raises(ValueError, match=msg):
        scale_transform(np.ones(3), transform=5)
    x = np.array([1.0, 2.0, 4.0])
    assert_allclose(scale_transform(x, transform="identity"), x - 2.0)


def test_scale_transform_center_false_deprecated():
    # False was used as the center 0
    x = np.array([-1.0, 2.0, 4.0])
    with pytest.warns(FutureWarning, match="center=False is deprecated"):
        res = smo.scale_transform(x, center=False)
    assert_equal(res, smo.scale_transform(x, center=0.0))
    for center in [True, np.False_]:
        with pytest.raises(ValueError, match="center should be median"):
            smo.scale_transform(x, center=center)


class TestTrimmedRAnova:

    @classmethod
    def setup_class(cls):
        x = [
            np.array(
                [
                    452.0,
                    874.0,
                    554.0,
                    447.0,
                    356.0,
                    754.0,
                    558.0,
                    574.0,
                    664.0,
                    682.0,
                    547.0,
                    435.0,
                    245.0,
                ]
            ),
            np.array(
                [
                    546.0,
                    547.0,
                    774.0,
                    465.0,
                    459.0,
                    665.0,
                    467.0,
                    365.0,
                    589.0,
                    534.0,
                    456.0,
                    651.0,
                    654.0,
                    665.0,
                    546.0,
                    537.0,
                ]
            ),
            np.array(
                [
                    785.0,
                    458.0,
                    886.0,
                    536.0,
                    669.0,
                    857.0,
                    821.0,
                    772.0,
                    732.0,
                    689.0,
                    654.0,
                    597.0,
                    830.0,
                    827.0,
                ]
            ),
        ]

        cls.x = x
        cls.get_results()  # attach k and results

    @classmethod
    def get_results(cls):
        cls.res_m = [549.3846153846154, 557.5, 722.3571428571429]
        # results from R WRS2
        # > t1w = t1way(y ~ g, df3, tr=1/13)
        cls.res_oneway = Holder(
            test=8.81531710400927,
            df1=2,
            df2=19.8903710685394,
            p_value=0.00181464966984701,
            effsize=0.647137153056774,
        )

        # > yt = yuen(y ~ g, df3[1:29, ], tr=1/13)  # WRS2
        cls.res_2s = Holder(
            test=0.161970203096559,
            conf_int=np.array([-116.437383793431, 99.9568643129114]),
            p_value=0.873436269777141,
            df=15.3931262881751,
            diff=-8.24025974025983,
            effsize=0.0573842557922749,
        )

        # from library onewaytests
        # > bft = bf.test(y ~ g, df3)
        cls.res_bfm = Holder(
            statistic=7.10900606421182,
            parameter=np.array([2, 31.4207256105052]),
            p_value=0.00283841965791224,
            alpha=0.05,
            method="Brown-Forsythe Test",
        )

        # > oww = oneway.test(y ~ g, df3, var.equal = FALSE)
        cls.res_wa = Holder(
            statistic=8.02355212103924,
            parameter=np.array([2, 24.272320628139]),
            p_value=0.00211423625518082,
            method=("One-way analysis of means (not assuming equal variances)"),
        )

        # > ow = oneway.test(y ~ g, df3, var.equal = TRUE)
        cls.res_fa = Holder(
            statistic=7.47403193349076,
            parameter=np.array([2, 40]),
            p_value=0.00174643304119871,
            method="One-way analysis of means",
        )

    def test_oneway(self):
        r1 = self.res_oneway
        r2s = self.res_2s
        res_bfm = self.res_bfm
        res_wa = self.res_wa
        res_fa = self.res_fa

        # check we got the correct data
        m = [x_i.mean() for x_i in self.x]
        assert_allclose(m, self.res_m, rtol=1e-13)

        # 3 sample case
        resg = smo.anova_oneway(self.x, use_var="unequal", trim_frac=1 / 13)
        # assert_allclose(res.statistic, res_bfm.statistic, rtol=1e-13)
        assert_allclose(resg.pvalue, r1.p_value, rtol=1e-13)
        assert_allclose(resg.df, [r1.df1, r1.df2], rtol=1e-13)  # df

        # 2-sample against yuen t-test
        resg = smo.anova_oneway(self.x[:2], use_var="unequal", trim_frac=1 / 13)
        # assert_allclose(res.statistic, res_bfm.statistic, rtol=1e-13)
        assert_allclose(resg.pvalue, r2s.p_value, rtol=1e-13)
        assert_allclose(resg.df, [1, r2s.df], rtol=1e-13)  # df

        # no trimming bfm
        res = smo.anova_oneway(self.x, use_var="bf")
        assert_allclose(res[0], res_bfm.statistic, rtol=1e-13)
        assert_allclose(res.pvalue2, res_bfm.p_value, rtol=1e-13)
        assert_allclose(res.df2, res_bfm.parameter, rtol=1e-13)  # df

        # no trimming welch
        res = smo.anova_oneway(self.x, use_var="unequal")
        assert_allclose(res.statistic, res_wa.statistic, rtol=1e-13)
        assert_allclose(res.pvalue, res_wa.p_value, rtol=1e-13)
        assert_allclose(res.df, res_wa.parameter, rtol=1e-13)  # df

        # no trimming standard anova
        res = smo.anova_oneway(self.x, use_var="equal")
        assert_allclose(res.statistic, res_fa.statistic, rtol=1e-13)
        assert_allclose(res.pvalue, res_fa.p_value, rtol=1e-13)
        assert_allclose(res.df, res_fa.parameter, rtol=1e-13)  # df
