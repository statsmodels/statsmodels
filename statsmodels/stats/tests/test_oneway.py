"""
Created on Wed Mar 18 17:45:51 2020

Author: Josef Perktold
License: BSD-3

"""
from statsmodels.compat.python import PYTHON_IMPL_WASM
from statsmodels.compat.scipy import SP_LT_115

from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import special

from statsmodels.regression.linear_model import OLS
from statsmodels.stats.contrast import (
    _offset_constraint,
    wald_test_noncent,
    wald_test_noncent_generic,
)
import statsmodels.stats.oneway as smo  # needed for function with `test`
from statsmodels.stats.oneway import (
    _power_equivalence_oneway_emp,
    anova_generic,
    anova_oneway,
    confint_effectsize_oneway,
    confint_noncentrality,
    effectsize_oneway,
    equivalence_oneway,
    equivalence_oneway_generic,
    f2_to_wellek,
    fstat_to_wellek,
    icc_oneway,
    power_equivalence_oneway,
    wellek_to_f2,
)
import statsmodels.stats.power as smpwr
from statsmodels.stats.robust_compare import scale_transform

# Reference values from R, see results/generate_results_oneway.R
R_ONEWAY = {
    case: dict(zip(table["name"], table["value"], strict=True))
    for case, table in pd.read_csv(
        Path(__file__).parent / "results" / "results_oneway.csv",
        float_precision="round_trip",
    ).groupby("case")
}


def test_oneway_effectsize():
    # examole 3 in Steiger 2004 Beyond the F-test, p. 169
    F = 5
    df1 = 3
    df2 = 76
    nobs = 80

    ci = confint_noncentrality(F, (df1, df2), alpha=0.05, alternative="two-sided")

    ci_es = confint_effectsize_oneway(F, (df1, df2), alpha=0.05)
    ci_steiger = ci_es.ci_f * np.sqrt(4 / 3)
    res_ci_steiger = [0.1764, 0.7367]
    res_ci_nc = np.asarray([1.8666, 32.563])

    assert_allclose(ci, res_ci_nc, atol=0.0001)
    assert_allclose(ci_es.ci_f_corrected, res_ci_steiger, atol=0.00006)
    assert_allclose(ci_steiger, res_ci_steiger, atol=0.00006)
    assert_allclose(ci_es.ci_f**2, res_ci_nc / nobs, atol=0.00006)
    assert_allclose(ci_es.ci_nc, res_ci_nc, atol=0.0001)


def test_effectsize_power():
    # example and results from PASS documentation
    n_groups = 3
    means = [527.86, 660.43, 649.14]
    vars_ = 107.4304**2
    nobs = 12
    es = effectsize_oneway(means, vars_, nobs, use_var="equal", ddof_between=0)
    es = np.sqrt(es)

    alpha = 0.05
    power = 0.8
    nobs_t = nobs * n_groups
    kwds = {
        "effect_size": es,
        "nobs": nobs_t,
        "alpha": alpha,
        "power": power,
        "k_groups": n_groups,
    }

    from statsmodels.stats.power import FTestAnovaPower

    res_pow = 0.8251
    res_es = 0.559
    kwds_ = kwds.copy()
    del kwds_["power"]
    p = FTestAnovaPower().power(**kwds_)
    assert_allclose(p, res_pow, atol=0.0001)
    assert_allclose(es, res_es, atol=0.0006)

    # example unequal sample sizes
    nobs = np.array([15, 9, 9])
    es = effectsize_oneway(means, vars_, nobs, use_var="equal", ddof_between=0)
    es = np.sqrt(es)
    kwds_.update(effect_size=es, nobs=nobs.sum())
    p = FTestAnovaPower().power(**kwds_)

    res_pow = 0.8297
    res_es = 0.590
    assert_allclose(p, res_pow, atol=0.0001)
    assert_allclose(es, res_es, atol=0.0006)


def test_effectsize_fstat():
    # results from R package `effectsize`, confint is 0.9 confidence
    # > es = F_to_eta2(45.8, 3, 35)
    Eta_Sq_partial = 0.796983758700696
    CI_eta2 = 0.685670133284926, 0.855981325777856  # reformated from output
    # > es = F_to_epsilon2(45.8, 3, 35)
    Epsilon_Sq_partial = 0.779582366589327
    CI_eps2 = 0.658727573280777, 0.843636867987386
    # > es = F_to_omega2(45.8, 3, 35)
    Omega_Sq_partial = 0.775086505190311
    CI_omega2 = 0.65286429480169, 0.840179680453464
    # > es = F_to_f(45.8, 3, 35)
    Cohens_f_partial = 1.98134153686695
    CI_f = 1.47694659580859, 2.43793847155554

    f_stat, df1, df2 = 45.8, 3, 35
    # nobs = df1 + df2 + 1  # not directly used in the following, only df
    fes = smo._fstat2effectsize(f_stat, (df1, df2))
    assert_allclose(np.sqrt(fes.f2), Cohens_f_partial, rtol=1e-13)
    assert_allclose(fes.eta2, Eta_Sq_partial, rtol=1e-13)
    assert_allclose(fes.eps2, Epsilon_Sq_partial, rtol=1e-13)
    assert_allclose(fes.omega2, Omega_Sq_partial, rtol=1e-13)

    ci_nc = confint_noncentrality(f_stat, (df1, df2), alpha=0.1)
    # the following replicates R package effectsize
    ci_es = smo._fstat2effectsize(ci_nc / df1, (df1, df2))
    assert_allclose(ci_es.eta2, CI_eta2, rtol=2e-4)
    assert_allclose(ci_es.eps2, CI_eps2, rtol=2e-4)
    assert_allclose(ci_es.omega2, CI_omega2, rtol=2e-4)
    assert_allclose(np.sqrt(ci_es.f2), CI_f, rtol=2e-4)


def test_effectsize_fstat_stata():
    # reference numbers computed with Stata 14
    # Stata 16 does not seem to have confint for omega2

    # esizei 2 40 7.47403193349075, level(90)
    eta2 = 0.2720398648288652
    lb_eta2 = 0.0742092468714613
    ub_eta2 = 0.4156116886974804
    omega2 = 0.2356418580703085
    # level = 90

    f_stat, df1, df2 = 7.47403193349075, 2, 40
    fes = smo._fstat2effectsize(f_stat, (df1, df2))
    assert_allclose(fes.eta2, eta2, rtol=1e-13)
    assert_allclose(fes.omega2, omega2, rtol=0.02)  # low agreement
    ci_es = smo.confint_effectsize_oneway(f_stat, (df1, df2), alpha=0.1)
    assert_allclose(ci_es.eta2, (lb_eta2, ub_eta2), rtol=1e-4)
    # Stata's limits for omega2, (0.02792, 0.38639), are the transform for
    # epsilon squared. The interval for the population omega squared,
    # nc / (nc + nobs), is the one of eta2.
    assert_allclose(ci_es.ci_omega2, (lb_eta2, ub_eta2), rtol=1e-4)


@pytest.mark.parametrize(
    "nobs, expected",
    [
        (None, (0.022800729237654523, 0.28928752368420585)),
        (100, (0.018324144160024512, 0.24564226760912825)),
    ],
)
def test_confint_effectsize_omega2_r(nobs, expected):
    # R MBESS 5.0.1 ci.omega2(F.value=5, df.1=3, df.2=76, N=nobs), where the
    # default nobs is df1 + df2 + 1 = 80
    res = confint_effectsize_oneway(5, (3, 76), nobs=nobs)
    # scipy.special.ncfdtrinc is only accurate to about 5e-5
    assert_allclose(res.ci_omega2, expected, rtol=1e-4)


def test_convert_effectsize_fsqu():
    # f2 = eta2 / (1 - eta2), e.g. eta2 = 0.2 is f2 = 0.2 / 0.8 = 0.25
    f2 = np.array([0.05, 0.25, 4.0])
    eta2 = np.array([1 / 21, 0.2, 0.8])
    res = smo.convert_effectsize_fsqu(f2=f2)
    assert_allclose(res.f2, f2, rtol=1e-13)
    assert_allclose(res.eta2, eta2, rtol=1e-13)
    res = smo.convert_effectsize_fsqu(eta2=eta2)
    assert_allclose(res.f2, f2, rtol=1e-13)
    assert_allclose(res.eta2, eta2, rtol=1e-13)
    # f2 is used if both are given
    res = smo.convert_effectsize_fsqu(f2=0.25, eta2=0.5)
    assert_allclose(res.eta2, 0.2, rtol=1e-13)
    # nothing to convert
    res = smo.convert_effectsize_fsqu()
    assert res.f2 is None
    assert res.eta2 is None


@pytest.mark.parametrize("center", ["median", "mean", "trimmed"])
def test_scale_transform(center):
    rs = np.random.RandomState(32832187)
    x = rs.randn(5, 3)
    xt = scale_transform(x, center=center, transform="abs", trim_frac=0.2, axis=0)
    xtt = scale_transform(x.T, center=center, transform="abs", trim_frac=0.2, axis=1)
    assert_allclose(xt.T, xtt, rtol=1e-13)
    xt0 = scale_transform(x[:, 0], center=center, transform="abs", trim_frac=0.2)
    assert_allclose(xt0, xt[:, 0], rtol=1e-13)
    assert_allclose(xt0, xtt[0, :], rtol=1e-13)


@pytest.mark.parametrize("transform", ["abs", "square", "identity"])
def test_scale_transform_transform_options(transform):
    rs = np.random.RandomState(32832188)
    x = rs.randn(20)
    xt = scale_transform(x, center="median", transform=transform)
    assert xt.shape == x.shape

    # center may be a plain number, transform may be a callable
    xt_num = scale_transform(x, center=0.0, transform=transform)
    assert xt_num.shape == x.shape

    xt_callable = scale_transform(x, center="median", transform=np.abs)
    assert_allclose(xt_callable, scale_transform(x, center="median", transform="abs"))

    with pytest.raises(ValueError, match="transform"):
        scale_transform(x, center="median", transform="not-a-transform")
    # neither a string nor a callable
    with pytest.raises(ValueError, match="transform should be"):
        scale_transform(x, center="median", transform=5)
    with pytest.raises(ValueError, match="center"):
        scale_transform(x, center="not-a-center", transform="abs")


# Reference values from R 4.6.2, with y and g as below
# > g <- c(rep(c("b", "a", "c"), 6), "c", "c", "a", "b")
# > oneway.test(y ~ g, var.equal = FALSE)  # use_var="unequal"
# > oneway.test(y ~ g, var.equal = TRUE)  # use_var="equal"
ANOVA_LONG_Y = np.array(
    [2.9, 3.0, 2.5, 2.6, 3.2, 3.8, 2.7, 4.0, 2.4, 2.8, 3.4]
    + [3.7, 2.2, 2.0, 4.1, 4.5, 3.9, 4.2, 3.7, 4.4, 5.0, 3.6]
)
ANOVA_LONG_G = np.array(list("bac" * 6 + "ccab"))


@pytest.mark.parametrize(
    "use_var, expected",
    [
        ("unequal", [1.019213294913495, 2, 12.294721974921492, 0.389444024572197]),
        ("equal", [0.953965183752419, 2, 19, 0.402906506831468]),
    ],
)
def test_anova_oneway_long_format(use_var, expected):
    # data in long format, the group labels are strings in no sorted order
    y, g = ANOVA_LONG_Y, ANOVA_LONG_G
    res = anova_oneway(y, groups=g, use_var=use_var)
    assert_allclose([res.statistic, *res.df, res.pvalue], expected, rtol=1e-12)
    assert_equal(res.nobs, [7, 7, 8])

    # the same samples in wide format, also with trimming and use_var="bf"
    data = [y[g == label] for label in ["c", "a", "b"]]
    for uv in [use_var, "bf"]:
        for trim_frac in [0, 0.2]:
            res_long = anova_oneway(y, groups=g, use_var=uv, trim_frac=trim_frac)
            res_wide = anova_oneway(data, use_var=uv, trim_frac=trim_frac)
            assert_allclose(res_long.statistic, res_wide.statistic, rtol=1e-13)
            assert_allclose(res_long.pvalue, res_wide.pvalue, rtol=1e-13)
            assert_allclose(res_long.df, res_wide.df, rtol=1e-13)


def test_anova_data_not_1d_raises():
    rng = np.random.default_rng(5639371)
    data = [rng.standard_normal((10, 1)), rng.standard_normal((12, 1))]
    with pytest.raises(ValueError, match="data arrays have to be one-dimensional"):
        anova_oneway(data)
    means = np.array([[0.0], [1.0]])
    with pytest.raises(ValueError, match="has to be one-dimensional"):
        anova_generic(means, np.ones(2), np.array([10, 12]))


class TestOnewayEquivalenc:

    @classmethod
    def setup_class(cls):
        y0 = [
            112.488,
            103.738,
            86.344,
            101.708,
            95.108,
            105.931,
            95.815,
            91.864,
            102.479,
            102.644,
        ]
        y1 = [
            100.421,
            101.966,
            99.636,
            105.983,
            88.377,
            102.618,
            105.486,
            98.662,
            94.137,
            98.626,
            89.367,
            106.204,
        ]
        y2 = [
            84.846,
            100.488,
            119.763,
            103.736,
            93.141,
            108.254,
            99.510,
            89.005,
            108.200,
            82.209,
            100.104,
            103.706,
            107.067,
        ]
        y3 = [
            100.825,
            100.255,
            103.363,
            93.230,
            95.325,
            100.288,
            94.750,
            107.129,
            98.246,
            96.365,
            99.740,
            106.049,
            92.691,
            93.111,
            98.243,
        ]

        n_groups = 4
        arrs_w = [np.asarray(yi) for yi in [y0, y1, y2, y3]]
        nobs = np.asarray([len(yi) for yi in arrs_w])
        nobs_mean = np.mean(nobs)
        means = np.asarray([yi.mean() for yi in arrs_w])
        stds = np.asarray([yi.std(ddof=1) for yi in arrs_w])
        cls.data = arrs_w  # TODO use `data`
        cls.means = means
        cls.nobs = nobs
        cls.stds = stds
        cls.n_groups = n_groups
        cls.nobs_mean = nobs_mean

    def test_equivalence_equal(self):
        # reference numbers from Jan and Shieh 2019, p. 5
        means = self.means
        nobs = self.nobs
        stds = self.stds
        n_groups = self.n_groups

        eps = 0.5
        res0 = anova_generic(means, stds**2, nobs, use_var="equal")
        f = res0.statistic
        res = equivalence_oneway_generic(
            f, n_groups, nobs.sum(), eps, res0.df, alpha=0.05, margin_type="wellek"
        )
        assert_allclose(res.pvalue, 0.0083, atol=5e-5)
        assert_equal(res.df, [3, 46])

        # the agreement for f-stat looks too low
        assert_allclose(f, 0.0926, atol=0.0006)

        res = equivalence_oneway(self.data, eps, use_var="equal", margin_type="wellek")
        assert_allclose(res.pvalue, 0.0083, atol=5e-5)
        assert_equal(res.df, [3, 46])

    def test_equivalence_welch(self):
        # reference numbers from Jan and Shieh 2019, p. 6
        means = self.means
        nobs = self.nobs
        stds = self.stds
        n_groups = self.n_groups
        vars_ = stds**2

        eps = 0.5
        res0 = anova_generic(
            means, vars_, nobs, use_var="unequal", welch_correction=False
        )
        f_stat = res0.statistic
        res = equivalence_oneway_generic(
            f_stat, n_groups, nobs.sum(), eps, res0.df, alpha=0.05, margin_type="wellek"
        )
        assert_allclose(res.pvalue, 0.0110, atol=0.001)
        assert_allclose(res.df, [3.0, 22.6536], atol=0.0006)

        # agreement for Welch f-stat looks too low b/c welch_correction=False
        assert_allclose(f_stat, 0.1102, atol=0.007)

        res = equivalence_oneway(
            self.data, eps, use_var="unequal", margin_type="wellek"
        )
        assert_allclose(res.pvalue, 0.0110, atol=5e-5)
        assert_allclose(res.df, [3.0, 22.6536], atol=0.0006)
        assert_allclose(res.f_stat, 0.1102, atol=1e-4)  # 0.007)

        # check post-hoc power, JS p. 6
        pow_ = _power_equivalence_oneway_emp(f_stat, n_groups, nobs, eps, res0.df)
        assert_allclose(pow_, 0.1552, atol=5e-5)

        pow_ = power_equivalence_oneway(
            eps,
            eps,
            nobs.sum(),
            n_groups=n_groups,
            df=None,
            alpha=0.05,
            margin_type="wellek",
        )
        assert_allclose(pow_, 0.05, atol=1e-13)

        nobs_t = nobs.sum()
        es = effectsize_oneway(means, vars_, nobs, use_var="unequal")
        es = np.sqrt(es)
        es_w0 = f2_to_wellek(es**2, n_groups)
        es_w = np.sqrt(fstat_to_wellek(f_stat, n_groups, nobs_t / n_groups))

        pow_ = power_equivalence_oneway(
            es_w,
            eps,
            nobs_t,
            n_groups=n_groups,
            df=None,
            alpha=0.05,
            margin_type="wellek",
        )
        assert_allclose(pow_, 0.1552, atol=0.007)
        assert_allclose(es_w0, es_w, atol=0.007)
        # the paper uses the Welch df and the statistic without the Welch
        # correction, the default df is nobs_t - n_groups
        pow_ = power_equivalence_oneway(
            es_w, eps, nobs_t, n_groups=n_groups, df=res0.df, margin_type="wellek"
        )
        assert_allclose(pow_, 0.1552, atol=5e-5)

        margin = wellek_to_f2(eps, n_groups)
        pow_ = power_equivalence_oneway(
            es**2,
            margin,
            nobs_t,
            n_groups=n_groups,
            df=None,
            alpha=0.05,
            margin_type="f2",
        )
        assert_allclose(pow_, 0.1552, atol=0.007)

    @pytest.mark.parametrize("margin_type", ["f2", "wellek"])
    def test_equivalence_critical_effectsize(self, margin_type):
        # the effect size and its critical value are in the units of
        # margin_type: f_stat * (n_groups - 1) / nobs_t for "f2" and
        # f_stat * (n_groups - 1) / nobs_mean for "wellek"
        from scipy import special

        nobs = self.nobs
        nobs_t = nobs.sum()
        n_groups = self.n_groups
        res0 = anova_generic(self.means, self.stds**2, nobs, use_var="equal")
        f_stat = res0.statistic
        if margin_type == "f2":
            margin, scale = 0.05, (n_groups - 1) / nobs_t
            nc = nobs_t * margin
        else:
            margin, scale = 0.5, (n_groups - 1) / self.nobs_mean
            nc = self.nobs_mean * margin**2
        res = equivalence_oneway_generic(
            f_stat, n_groups, nobs, margin, res0.df, margin_type=margin_type
        )
        assert_allclose(res.effectsize, f_stat * scale, rtol=1e-13)
        assert_allclose(res.crit_es, res.crit_f * scale, rtol=1e-13)
        # the critical value is the alpha quantile at the margin
        assert_allclose(special.ncfdtr(*res0.df, nc, res.crit_f), 0.05, rtol=1e-8)
        assert_equal(res.reject, f_stat < res.crit_f)


@pytest.mark.parametrize("use_var", ["unequal", "equal", "bf"])
def test_equivalence_effectsize_f2(use_var):
    # with margin_type="f2" the effect size is Cohen's f squared, noncentrality
    # divided by nobs_t, the same definition as in effectsize_oneway
    means = np.array([-0.5, 0, 0, 0.5])
    vars_ = np.arange(1.0, 5)
    nobs = np.array([10, 12, 13, 15])
    res0 = anova_generic(means, vars_, nobs, use_var=use_var, welch_correction=False)
    res = equivalence_oneway_generic(res0.statistic, 4, nobs, 0.1, res0.df)
    f2 = effectsize_oneway(means, vars_, nobs, use_var=use_var)
    assert_allclose(res.effectsize, f2, rtol=1e-12)
    # an F statistic at the critical value has the critical effect size
    res_crit = equivalence_oneway_generic(res.crit_f, 4, nobs, 0.1, res0.df)
    assert_allclose(res_crit.effectsize, res.crit_es, rtol=1e-12)
    assert_allclose(res_crit.pvalue, 0.05, rtol=1e-8)
    # the same effect size with the other margin type
    res_w = equivalence_oneway_generic(
        res0.statistic, 4, nobs, f2_to_wellek(0.1, 4), res0.df, margin_type="wellek"
    )
    assert_allclose(res_w.effectsize, f2 * 4, rtol=1e-12)
    assert_allclose(res_w.crit_es, res.crit_es * 4, rtol=1e-10)


def test_equivalence_effectsize_wellek_f2():
    # both margin types estimate the same effect size. TOSTER 0.8.6
    # equ_ftest(2, 3, 46) has partial eta squared 0.11538, which is f squared
    # 0.12 with denominator nobs_t = 50
    res = equivalence_oneway_generic(2.0, 4, 50, 0.1, (3, 46))
    res_w = equivalence_oneway_generic(
        2.0, 4, 50, f2_to_wellek(0.1, 4), (3, 46), margin_type="wellek"
    )
    assert_allclose(res.effectsize, 0.12, rtol=1e-12)
    es_w = wellek_to_f2(np.sqrt(res_w.effectsize), 4)
    assert_allclose(res.effectsize, es_w, rtol=1e-12)
    crit_es_w = wellek_to_f2(np.sqrt(res_w.crit_es), 4)
    assert_allclose(res.crit_es, crit_es_w, rtol=1e-10)
    assert_allclose(res.pvalue, res_w.pvalue, rtol=1e-10)


class TestOnewayScale:

    @classmethod
    def setup_class(cls):
        yt0 = np.array(
            [
                102.0,
                320.0,
                0.0,
                107.0,
                198.0,
                200.0,
                4.0,
                20.0,
                110.0,
                128.0,
                7.0,
                119.0,
                309.0,
            ]
        )

        yt1 = np.array(
            [
                0.0,
                1.0,
                228.0,
                81.0,
                87.0,
                119.0,
                79.0,
                181.0,
                43.0,
                12.0,
                90.0,
                105.0,
                108.0,
                119.0,
                0.0,
                9.0,
            ]
        )
        yt2 = np.array(
            [
                33.0,
                294.0,
                134.0,
                216.0,
                83.0,
                105.0,
                69.0,
                20.0,
                20.0,
                63.0,
                98.0,
                155.0,
                78.0,
                75.0,
            ]
        )

        y0 = np.array(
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
        )
        y1 = np.array(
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
        )
        y2 = np.array(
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
        )

        n_groups = 3
        data = [y0, y1, y2]
        nobs = np.asarray([len(yi) for yi in data])
        nobs_mean = np.mean(nobs)
        means = np.asarray([yi.mean() for yi in data])
        stds = np.asarray([yi.std(ddof=1) for yi in data])
        cls.data = data
        cls.data_transformed = [yt0, yt1, yt2]
        cls.means = means
        cls.nobs = nobs
        cls.stds = stds
        cls.n_groups = n_groups
        cls.nobs_mean = nobs_mean

    def test_means(self):

        # library onewaystats, BF test for equality of means
        # st = bf.test(y ~ g, df3)
        statistic = 7.10900606421182
        parameter = [2, 31.4207256105052]
        p_value = 0.00283841965791224
        # method = 'Brown-Forsythe Test'
        res = anova_oneway(self.data, use_var="bf")

        # R bf.test uses original BF df_num
        assert_allclose(res.pvalue2, p_value, rtol=1e-13)
        assert_allclose(res.statistic, statistic, rtol=1e-13)
        assert_allclose([res.df_num2, res.df_denom], parameter)

    def test_levene(self):
        data = self.data

        # lawstat: Test Statistic = 1.0866123063642, p-value = 0.3471072204516
        statistic = 1.0866123063642
        p_value = 0.3471072204516
        res0 = smo.test_scale_oneway(
            data, method="equal", center="median", transform="abs", trim_frac_mean=0.2
        )
        assert_allclose(res0.pvalue, p_value, rtol=1e-13)
        assert_allclose(res0.statistic, statistic, rtol=1e-13)

        # library car
        # > lt = leveneTest(y ~ g, df3, center=mean, trim=0.2)
        statistic = 1.10732113109744
        p_value = 0.340359251994645
        df = [2, 40]
        res0 = smo.test_scale_oneway(
            data, method="equal", center="trimmed", transform="abs", trim_frac_mean=0.2
        )
        assert_allclose(res0.pvalue, p_value, rtol=1e-13)
        assert_allclose(res0.statistic, statistic, rtol=1e-13)
        assert_allclose(res0.df, df)

        # library(onewaytests)
        # test uses mean as center
        # > st = homog.test(y ~ g, df3)
        statistic = 1.07894485177512
        parameter = [2, 40]  # df
        p_value = 0.349641166869223
        # method = "Levene's Homogeneity Test"
        res0 = smo.test_scale_oneway(
            data, method="equal", center="mean", transform="abs", trim_frac_mean=0.2
        )
        assert_allclose(res0.pvalue, p_value, rtol=1e-13)
        assert_allclose(res0.statistic, statistic, rtol=1e-13)
        assert_allclose(res0.df, parameter)

        # > st = homog.test(y ~ g, df3, method = "Bartlett")
        statistic = 3.01982414477323
        # parameter = 2  # scipy bartlett does not return df
        p_value = 0.220929402900495
        # method = "Bartlett's Homogeneity Test"
        # Bartlett is in scipy.stats
        from scipy import stats

        stat, pv = stats.bartlett(*data)
        assert_allclose(pv, p_value, rtol=1e-13)
        assert_allclose(stat, statistic, rtol=1e-13)

    def test_options(self):
        # regression tests for options,
        # many might not be implemented in other packages
        data = self.data

        # regression numbers from initial run
        statistic, p_value = 1.0173464626246675, 0.3763806150460239
        df = (2.0, 24.40374758005409)
        res = smo.test_scale_oneway(
            data, method="unequal", center="median", transform="abs", trim_frac_mean=0.2
        )
        assert_allclose(res.pvalue, p_value, rtol=1e-13)
        assert_allclose(res.statistic, statistic, rtol=1e-13)
        assert_allclose(res.df, df)

        statistic, p_value = 1.0329722145270606, 0.3622778213868562
        df = (1.83153791573948, 30.6733640949525)
        p_value2 = 0.3679999679787619
        df2 = (2, 30.6733640949525)
        res = smo.test_scale_oneway(
            data, method="bf", center="median", transform="abs", trim_frac_mean=0.2
        )
        assert_allclose(res.pvalue, p_value, rtol=1e-13)
        assert_allclose(res.statistic, statistic, rtol=1e-13)
        assert_allclose(res.df, df)
        assert_allclose(res.pvalue2, p_value2, rtol=1e-13)
        assert_allclose(res.df2, df2)

        statistic, p_value = 1.7252431333701745, 0.19112038168209514
        df = (2.0, 40.0)
        res = smo.test_scale_oneway(
            data, method="equal", center="mean", transform="square", trim_frac_mean=0.2
        )
        assert_allclose(res.pvalue, p_value, rtol=1e-13)
        assert_allclose(res.statistic, statistic, rtol=1e-13)
        assert_equal(res.df, df)

        statistic, p_value = 0.4129696057329463, 0.6644711582864451
        df = (2.0, 40.0)
        res = smo.test_scale_oneway(
            data,
            method="equal",
            center="mean",
            transform=lambda x: np.log(x * x),
            trim_frac_mean=0.2,
        )
        assert_allclose(res.pvalue, p_value, rtol=1e-13)
        assert_allclose(res.statistic, statistic, rtol=1e-13)
        assert_allclose(res.df, df)

        # compare no transform with standard anova
        res = smo.test_scale_oneway(
            data, method="unequal", center=0, transform="identity", trim_frac_mean=0.2
        )
        res2 = anova_oneway(self.data, use_var="unequal")

        assert_allclose(res.pvalue, res2.pvalue, rtol=1e-13)
        assert_allclose(res.statistic, res2.statistic, rtol=1e-13)
        assert_allclose(res.df, res2.df)

    def test_equivalence(self):
        data = self.data

        # compare no transform with standard anova
        res = smo.equivalence_scale_oneway(
            data, 0.5, method="unequal", center=0, transform="identity"
        )
        res2 = equivalence_oneway(self.data, 0.5, use_var="unequal")

        assert_allclose(res.pvalue, res2.pvalue, rtol=1e-13)
        assert_allclose(res.statistic, res2.statistic, rtol=1e-13)
        assert_allclose(res.df, res2.df)

        res = smo.equivalence_scale_oneway(
            data, 0.5, method="bf", center=0, transform="identity"
        )
        res2 = equivalence_oneway(self.data, 0.5, use_var="bf")

        assert_allclose(res.pvalue, res2.pvalue, rtol=1e-13)
        assert_allclose(res.statistic, res2.statistic, rtol=1e-13)
        assert_allclose(res.df, res2.df)

    @pytest.mark.parametrize("container", ["ndarray", "list", "frame"])
    def test_long_format(self, container):
        # groups was documented but not a parameter
        y = np.concatenate(self.data)
        nobs = [len(x) for x in self.data]
        labels = np.repeat(["c", "a", "b"], nobs)
        data = {
            "ndarray": y,
            "list": list(y),
            "frame": pd.DataFrame({"y": y}),
        }[container]

        # lawstat: Test Statistic = 1.0866123063642, p-value = 0.3471072204516
        res = smo.test_scale_oneway(
            data,
            method="equal",
            center="median",
            transform="abs",
            trim_frac_mean=0.2,
            groups=labels,
        )
        assert_allclose(res.statistic, 1.0866123063642, rtol=1e-13)
        assert_allclose(res.pvalue, 0.3471072204516, rtol=1e-12)
        # the samples are ordered by label, a, b, c
        assert_equal(res.nobs, [nobs[1], nobs[2], nobs[0]])

        res = smo.equivalence_scale_oneway(
            data, 0.5, method="bf", center=0, transform="identity", groups=labels
        )
        res2 = equivalence_oneway(y, 0.5, groups=labels, use_var="bf")
        assert_allclose(res.pvalue, res2.pvalue, rtol=1e-13)
        assert_allclose(res.statistic, res2.statistic, rtol=1e-13)
        assert_allclose(res.df, res2.df, rtol=1e-13)

    def test_wide_dataframe(self):
        # one sample per column, the columns were iterated as labels
        from scipy import stats

        nobs = min(len(x) for x in self.data)
        samples = [x[:nobs] for x in self.data]
        data = pd.DataFrame(np.column_stack(samples), columns=["y0", "y1", "y2"])
        res = smo.test_scale_oneway(data, method="equal", center="median")
        res_sp = stats.levene(*samples, center="median")
        assert_allclose([res.statistic, res.pvalue], res_sp, rtol=1e-12)

        res = smo.equivalence_scale_oneway(data, 0.5, method="unequal")
        res2 = smo.equivalence_scale_oneway(samples, 0.5, method="unequal")
        assert_allclose(res.pvalue, res2.pvalue, rtol=1e-13)
        assert_allclose(res.statistic, res2.statistic, rtol=1e-13)


# ncfdtr of SciPy 1.14 is less accurate
NCF_RTOL = 5e-5 if PYTHON_IMPL_WASM or SP_LT_115 else 2e-7


def _assert_anova_r(res, case):
    expected = [R_ONEWAY[case][k] for k in ("statistic", "df1", "df2", "pvalue")]
    assert_allclose([res.statistic, *res.df, res.pvalue], expected, rtol=1e-12)


def _assert_equivalence_r(res, case):
    expected = R_ONEWAY[case]
    assert_allclose(res.statistic, expected["statistic"], rtol=1e-12)
    assert_allclose(res.df, [expected["df1"], expected["df2"]], rtol=1e-12)
    # noncentral pf and qf of R have an absolute error of about 1e-9, which
    # are up to 5e-8 relative. effectsize is not compared.
    expected = [expected[k] for k in ("eq_pvalue", "eq_crit_f", "eq_power_zero")]
    assert_allclose([res.pvalue, res.crit_f, res.power_zero], expected, rtol=NCF_RTOL)


@pytest.mark.parametrize(
    "method, use_var, welch_correction",
    [
        ("unequal", "unequal", True),
        ("uncorrected", "unequal", False),
        ("equal", "equal", True),
        ("bf", "bf", True),
    ],
)
@pytest.mark.parametrize(
    "case, trim_frac", [("means", 0), ("means_trim", 0.2), ("scale3", 0)]
)
def test_anova_equivalence_r(case, trim_frac, method, use_var, welch_correction):
    cls = TestOnewayScale if case == "scale3" else TestOnewayEquivalenc
    cls.setup_class()
    kwds = {
        "use_var": use_var,
        "welch_correction": welch_correction,
        "trim_frac": trim_frac,
    }
    case = f"{case}_{method}"
    res = anova_oneway(cls.data, **kwds)
    _assert_anova_r(res, case)
    # margin_type="f2" is the default
    _assert_equivalence_r(equivalence_oneway(cls.data, 0.1, **kwds), case)
    if trim_frac == 0:
        kwds.pop("trim_frac")
        res = anova_generic(cls.means, cls.stds**2, cls.nobs, **kwds)
        _assert_anova_r(res, case)
        res = equivalence_oneway_generic(
            res.statistic, cls.n_groups, cls.nobs, 0.1, res.df
        )
        _assert_equivalence_r(res, case)


def test_anova_trimmed_t1way():
    TestOnewayEquivalenc.setup_class()
    res = anova_oneway(TestOnewayEquivalenc.data, use_var="unequal", trim_frac=0.2)
    _assert_anova_r(res, "means_t1way")


@pytest.mark.parametrize("method", ["unequal", "equal", "bf"])
@pytest.mark.parametrize("transform", ["abs", "square"])
@pytest.mark.parametrize("center", ["median", "mean", "trimmed"])
def test_scale_oneway_r(center, transform, method):
    TestOnewayScale.setup_class()
    kwds = {
        "method": method,
        "center": center,
        "transform": transform,
        "trim_frac_mean": 0.2,
    }
    case = f"{center}_{transform}_{method}"
    _assert_anova_r(smo.test_scale_oneway(TestOnewayScale.data, **kwds), case)
    res = smo.equivalence_scale_oneway(TestOnewayScale.data, 0.1, **kwds)
    _assert_equivalence_r(res, case)


@pytest.mark.parametrize("method", ["unequal", "equal", "bf"])
def test_scale_oneway_trim_anova_r(method):
    TestOnewayScale.setup_class()
    data = TestOnewayScale.data
    case = f"median_abs_trim_{method}"
    res = smo.test_scale_oneway(data, method=method, trim_frac_anova=0.1)
    _assert_anova_r(res, case)
    if method == "unequal":
        _assert_anova_r(res, "median_abs_t1way")
    res = smo.equivalence_scale_oneway(data, 0.1, method=method, trim_frac_anova=0.1)
    _assert_equivalence_r(res, case)


@pytest.mark.parametrize("use_var", ["unequal", "equal", "bf"])
def test_effectsize_oneway_r(use_var):
    means = np.array([-0.5, 0, 0, 0.5])
    vars_ = np.arange(1, 5)
    nobs = np.array([10, 12, 13, 15])
    expected = R_ONEWAY["effectsize"]
    f2 = effectsize_oneway(means, vars_, nobs, use_var=use_var)
    assert_allclose(f2, expected[use_var], rtol=1e-12)
    if use_var == "equal":
        # with ddof_between = k_groups, f2 is ssr_between / ssr_within
        f2 = effectsize_oneway(means, vars_, nobs, use_var=use_var, ddof_between=4)
        assert_allclose(f2, expected["equal_ddof"], rtol=1e-12)
    else:
        # The power is an approximation, here with a relative error of 3% for
        # Welch and 2% for "bf". The standard error of the 20,000 simulated
        # tests is 0.7% and 0.9%.
        power = smpwr.FTestAnovaPower().power(np.sqrt(f2), 100, 0.05, k_groups=4)
        assert_allclose(power, R_ONEWAY["power_sim"][use_var], rtol=0.05)


@pytest.mark.parametrize("nobs", [None, 80, 100])
def test_confint_effectsize_nobs_r(nobs):
    # The interval for the population omega squared, nc / (nc + nobs), of
    # Steiger (2004) and MBESS::ci.omega2 is the attribute eta2.
    # The default nobs is df1 + df2 + 1 = 80.
    res = confint_effectsize_oneway(5, (3, 76), nobs=nobs)
    expected = R_ONEWAY[f"ci_omega2_{nobs or 80}"]
    # scipy.special.ncfdtrinc is only accurate to about 5e-5
    assert_allclose(res.eta2, [expected["lower"], expected["upper"]], rtol=1e-4)


@pytest.mark.parametrize("df2", [57, 30.5])
def test_power_equivalence_oneway_r(df2):
    expected = R_ONEWAY[f"power_equivalence_{df2:g}"]
    # rtol, see _assert_equivalence_r
    for f2_alt, name in [(0.02, "power"), (0, "power_zero")]:
        power = power_equivalence_oneway(f2_alt, 0.1, 60, df=(2, df2))
        assert_allclose(power, expected[name], rtol=NCF_RTOL)


class TestOnewayOLS:

    @classmethod
    def setup_class(cls):
        y0 = [
            112.488,
            103.738,
            86.344,
            101.708,
            95.108,
            105.931,
            95.815,
            91.864,
            102.479,
            102.644,
        ]
        y1 = [
            100.421,
            101.966,
            99.636,
            105.983,
            88.377,
            102.618,
            105.486,
            98.662,
            94.137,
            98.626,
            89.367,
            106.204,
        ]
        y2 = [
            84.846,
            100.488,
            119.763,
            103.736,
            93.141,
            108.254,
            99.510,
            89.005,
            108.200,
            82.209,
            100.104,
            103.706,
            107.067,
        ]
        y3 = [
            100.825,
            100.255,
            103.363,
            93.230,
            95.325,
            100.288,
            94.750,
            107.129,
            98.246,
            96.365,
            99.740,
            106.049,
            92.691,
            93.111,
            98.243,
        ]

        cls.k_groups = k = 4
        cls.data = data = [y0, y1, y2, y3]
        cls.nobs = nobs = np.asarray([len(yi) for yi in data])
        groups = np.repeat(np.arange(k), nobs)
        cls.ex = (groups[:, None] == np.arange(k)).astype(np.int64)
        cls.y = np.concatenate(data)

    def test_ols_noncentrality(self):
        k = self.k_groups

        res_ols = OLS(self.y, self.ex).fit()
        nobs_t = res_ols.model.nobs

        # constraint
        c_equal = -np.eye(k)[1:]
        c_equal[:, 0] = 1
        v = np.zeros(c_equal.shape[0])

        # noncentrality at estimated parameters
        wt = res_ols.wald_test(c_equal, scalar=True)
        df_num, df_denom = wt.df_num, wt.df_denom

        cov_p = res_ols.cov_params()

        nc_wt = wald_test_noncent_generic(
            res_ols.params, c_equal, v, cov_p, diff=None, joint=True
        )
        assert_allclose(nc_wt, wt.statistic * wt.df_num, rtol=1e-13)

        nc_wt2 = wald_test_noncent(
            res_ols.params, c_equal, v, res_ols, diff=None, joint=True
        )
        assert_allclose(nc_wt2, nc_wt, rtol=1e-13)

        es_ols = nc_wt / nobs_t
        es_oneway = smo.effectsize_oneway(
            res_ols.params, res_ols.scale, self.nobs, use_var="equal"
        )
        assert_allclose(es_ols, es_oneway, rtol=1e-13)

        alpha = 0.05
        pow_ols = smpwr.ftest_power(np.sqrt(es_ols), df_denom, df_num, alpha, ncc=1)
        pow_oneway = smpwr.ftest_anova_power(
            np.sqrt(es_oneway), nobs_t, alpha, k_groups=k, df=None
        )
        assert_allclose(pow_ols, pow_oneway, rtol=1e-13)

        # noncentrality at other params
        params_alt = res_ols.params * 0.75
        # compute constraint value so we can get noncentrality from wald_test
        v_off = _offset_constraint(c_equal, res_ols.params, params_alt)
        wt_off = res_ols.wald_test((c_equal, v + v_off), scalar=True)
        nc_wt_off = wald_test_noncent_generic(
            params_alt, c_equal, v, cov_p, diff=None, joint=True
        )
        assert_allclose(nc_wt_off, wt_off.statistic * wt_off.df_num, rtol=1e-13)

        # check vectorized version, joint=False
        nc_wt_vec = wald_test_noncent_generic(
            params_alt, c_equal, v, cov_p, diff=None, joint=False
        )
        for i in range(c_equal.shape[0]):
            nc_wt_i = wald_test_noncent_generic(
                params_alt,
                c_equal[i : i + 1],
                v[i : i + 1],
                cov_p,
                diff=None,
                joint=False,
            )
            assert_allclose(nc_wt_vec[i], nc_wt_i, rtol=1e-13)


@pytest.mark.parametrize("n_groups", [2, 3, 5])
def test_simulate_equivalence_k_groups(n_groups):
    # the simulation unpacked exactly four samples and raised for any other
    # number of groups
    rng_seed = 8723145
    means = np.linspace(-0.1, 0.1, n_groups)
    nobs = np.arange(10, 10 + 2 * n_groups, 2)
    vars_ = np.linspace(0.5, 2.0, n_groups)
    k_mc = 2
    res = smo.simulate_power_equivalence_oneway(
        means, nobs, 0.5, vars_=vars_, k_mc=k_mc, rng=np.random.default_rng(rng_seed)
    )
    assert res.pvalue.shape == (k_mc, 3)

    # each replication by hand, with the same draws in the same order
    rng = np.random.default_rng(rng_seed)
    for j in range(k_mc):
        data = [
            m + np.sqrt(v) * rng.standard_normal(n)
            for n, m, v in zip(nobs, means, vars_, strict=True)
        ]
        for i, use_var in enumerate(["unequal", "equal", "bf"]):
            res_i = equivalence_oneway(data, 0.5, use_var=use_var)
            assert_allclose(res.pvalue[j, i], res_i.pvalue, rtol=1e-13)
            # Wellek's effect size, f_stat * (n_groups - 1) / nobs_mean
            es = res_i.f_stat * (n_groups - 1) / nobs.mean()
            assert_allclose(res.f_stat[j, i], es, rtol=1e-13)


def test_simulate_equivalence_four_groups_unchanged():
    # the same seed gives the same draws and results for four groups as
    # before groups other than four were supported, the values are from the
    # implementation that unpacked four samples (statsmodels 0.16.0.dev)
    means = np.array([0.0, 0.1, 0.0, -0.1])
    nobs = np.array([10, 12, 13, 15])
    vars_ = np.array([1.0, 2.0, 1.5, 0.5])
    res = smo.simulate_power_equivalence_oneway(
        means, nobs, 0.5, vars_=vars_, k_mc=3, rng=np.random.default_rng(20261129)
    )
    f_stat = [
        [0.04641872940842422, 0.05612791478867048, 0.05525135527886372],
        [0.23356248381545047, 0.18666566572352136, 0.18274586810687857],
        [0.6324359101988646, 0.34066617607772953, 0.33636618620695186],
    ]
    assert_allclose(res.f_stat, f_stat, rtol=1e-12)
    pvalue = [
        [1.4468167242846367e-06, 2.1424499882427081e-06, 2.3339789271364463e-06],
        [2.1777106732056122e-04, 7.9743958356015855e-05, 5.6844543917975763e-05],
        [1.1350368770709766e-02, 7.5393555724152577e-04, 4.3742132033451137e-04],
    ]
    # the p-values also depend on the noncentral F cdf of scipy.special, which
    # differs between SciPy versions by up to about 3e-5 relative (1.14
    # against 1.18); the draws themselves are checked by f_stat above
    assert_allclose(res.pvalue, pvalue, rtol=1e-4)
    assert res.reject.all()


def test_simulate_equivalence():
    # regression test, needs large k_mc to be reliable

    k_groups = 4
    k_repl = 10
    nobs = np.array([10, 12, 13, 15]) * k_repl
    means = np.array([-1, 0, 0, 1]) * 0.12
    vars_ = np.array([1, 2, 3, 4])
    nobs_t = nobs.sum()

    eps = 0.0191 * 10
    opt_var = ["unequal", "equal", "bf"]
    k_mc = 100
    rs = np.random.RandomState(987126)
    res_mc = smo.simulate_power_equivalence_oneway(
        means,
        nobs,
        eps,
        vars_=vars_,
        k_mc=k_mc,
        trim_frac=0.1,
        options_var=opt_var,
        margin_type="wellek",
        rng=rs,
    )

    frac_reject = (res_mc.pvalue <= 0.05).sum(0) / k_mc
    assert_allclose(frac_reject, [0.17, 0.18, 0.14], atol=0.001)
    # result with k_mc = 10000 is [0.1466, 0.1871, 0.1606]
    # similar to asy below, but not very close for all

    es_alt_li = []
    for uv in opt_var:
        es = effectsize_oneway(means, vars_, nobs, use_var=uv)
        es_alt_li.append(es)

    # compute asy power as comparison
    margin = wellek_to_f2(eps, k_groups)
    pow_ = [
        power_equivalence_oneway(
            es_,
            margin,
            nobs_t,
            n_groups=k_groups,
            df=None,
            alpha=0.05,
            margin_type="f2",
        )
        for es_ in es_alt_li
    ]
    # regression test numbers
    assert_allclose(pow_, [0.147749, 0.173358, 0.177412], atol=0.007)


def test_simulate_equivalence_defaults():
    # the defaults are unit variances and all three use_var options
    means = np.array([0.0, 0.1, 0.0, -0.1])
    nobs = np.array([10, 12, 13, 15])
    k_mc = 3
    res = smo.simulate_power_equivalence_oneway(
        means, nobs, 0.5, k_mc=k_mc, rng=np.random.default_rng(9876123)
    )
    assert res.pvalue.shape == (k_mc, 3)
    assert res.other.shape == (k_mc, 9)

    # first replication by hand, with the same draws
    rng = np.random.default_rng(9876123)
    data = [m + rng.standard_normal(n) for n, m in zip(nobs, means, strict=True)]
    for i, use_var in enumerate(["unequal", "equal", "bf"]):
        res_i = equivalence_oneway(data, 0.5, use_var=use_var)
        assert_allclose(res.pvalue[0, i], res_i.pvalue, rtol=1e-13)
        assert_equal(res.reject[0, i], res_i.reject)
        assert_allclose(
            res.other[0, 3 * i : 3 * i + 3],
            [res_i.crit_f, res_i.crit_es, res_i.power_zero],
            rtol=1e-13,
        )
        # Wellek's effect size, f_stat * (n_groups - 1) / nobs_mean
        assert_allclose(res.f_stat[0, i], res_i.f_stat * 3 / 12.5, rtol=1e-13)


def test_power_equivalence_oneway_options():
    from scipy import stats

    nobs_t, n_groups = 60, 3
    df = (n_groups - 1, nobs_t - n_groups)
    f2_alt, margin = 0.02, 0.1
    pow_ = power_equivalence_oneway(f2_alt, margin, nobs_t, n_groups=n_groups)
    pow_df = power_equivalence_oneway(f2_alt, margin, nobs_t, df=df)
    assert_allclose(pow_df, pow_, rtol=1e-13)
    # the test rejects if the F statistic is below the alpha quantile of the
    # noncentral F distribution at the margin, scipy.stats.ncf is a separate
    # implementation of the noncentral F distribution
    crit = stats.ncf.ppf(0.05, *df, nobs_t * margin)
    assert_allclose(pow_, stats.ncf.cdf(crit, *df, nobs_t * f2_alt), rtol=1e-6)
    # zero effect size under the alternative: central F distribution
    pow0 = power_equivalence_oneway(0, margin, nobs_t, n_groups=n_groups)
    assert_allclose(pow0, stats.f.cdf(crit, *df), rtol=1e-6)

    with pytest.raises(ValueError, match="either df or n_groups"):
        power_equivalence_oneway(f2_alt, margin, nobs_t)
    with pytest.raises(ValueError, match="n_groups has to be provided"):
        power_equivalence_oneway(f2_alt, margin, nobs_t, df=df, margin_type="wellek")
    with pytest.raises(ValueError, match="`margin_type` should be"):
        power_equivalence_oneway(
            f2_alt, margin, nobs_t, n_groups=n_groups, margin_type="eta2"
        )


def test_equivalence_oneway_margin_type_raises():
    rng = np.random.default_rng(3654365)
    data = [rng.standard_normal(20) for _ in range(3)]
    with pytest.raises(ValueError, match="`margin_type` should be"):
        equivalence_oneway(data, 0.5, margin_type="eta2")


def test_confint_noncentrality_alternative():
    f_stat, df = 5.0, (2, 30)
    # undocumented "2s"/"ts" aliases still work but warn
    for alias in ("2s", "ts"):
        with pytest.warns(FutureWarning, match="is a deprecated alias"):
            ci_alias = confint_noncentrality(f_stat, df, alternative=alias)
        ci = confint_noncentrality(f_stat, df, alternative="two-sided")
        assert_allclose(ci_alias, ci)

    # only "two-sided" is implemented; "larger"/"smaller" must still raise,
    # now as a ValueError from the shared alternative validation rather
    # than a NotImplementedError
    with pytest.raises(ValueError, match="alternative must be one of"):
        confint_noncentrality(f_stat, df, alternative="larger")


def test_confint_noncentrality_invalid_alpha_raises():
    # alpha outside (0, 1) previously returned nan upper bounds silently
    # (e.g. [1957.5, nan] for alpha=2)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smo.confint_noncentrality(3.0, (3, 57), alpha=2)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smo.confint_noncentrality(3.0, (3, 57), alpha=0)
    # confint_effectsize_oneway delegates and is covered transitively
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smo.confint_effectsize_oneway(2.0, (3, 57), alpha=2)


@pytest.mark.parametrize(
    "f_stat",
    [
        [5.0, 1.0],
        np.array([5.0, 1.0, 8.0]),
        [[5.0], [1.0]],
        pd.Series([5.0, 0.2, 8.0]),
        [5.0],
    ],
    ids=["list", "array", "column", "series", "length-1"],
)
def test_confint_noncentrality_array_f_stat(f_stat):
    # k F-statistics give k intervals, each row is the interval of one
    # F-statistic. Two F-statistics were each paired with one of the two
    # confidence levels, [0.42, 9.97] for [5, 1], other lengths raised.
    from scipy import stats

    df = (2, 30)
    values = np.asarray(f_stat, dtype=float).ravel()
    ci = confint_noncentrality(f_stat, df, alpha=0.1)
    assert ci.shape == (len(values), 2)
    es = confint_effectsize_oneway(f_stat, df, alpha=0.1)
    for i, f in enumerate(values):
        ci_f = confint_noncentrality(f, df, alpha=0.1)
        assert ci_f.shape == (2,)
        assert_allclose(ci[i], ci_f, rtol=1e-12)
        # the noncentral F cdf at a positive limit is 1 - alpha / 2 or
        # alpha / 2, scipy.stats.ncf is a separate implementation, the
        # tolerance is that of the root search in ncfdtrinc
        positive = ci_f > 0
        assert_allclose(
            stats.ncf.cdf(f, *df, ci_f[positive]),
            np.array([0.95, 0.05])[positive],
            rtol=1e-4,
        )
        # the effect sizes at the limits, row by row
        es_f = confint_effectsize_oneway(f, df, alpha=0.1)
        for name in es._fields:
            assert getattr(es, name).shape == (len(values), 2)
            assert_allclose(getattr(es, name)[i], getattr(es_f, name), rtol=1e-12)


@pytest.mark.parametrize("f_stat", [[[5.0, 1.0]], np.ones((2, 2)), np.ones((2, 1, 2))])
def test_confint_noncentrality_f_stat_shape_raises(f_stat):
    # a row of two F-statistics paired each with one confidence level
    df = (2, 30)
    with pytest.raises(ValueError, match="f_stat must"):
        confint_noncentrality(f_stat, df)
    with pytest.raises(ValueError, match="f_stat must"):
        confint_effectsize_oneway(f_stat, df)


def test_effectsize_oneway_invalid_inputs_raise():
    means = np.array([1.0, 2.0, 3.0])
    # negative group variances are invalid; previously they silently
    # produced a meaningless negative effect size
    with pytest.raises(ValueError, match="vars_ must be non-negative"):
        effectsize_oneway(means, np.array([1.0, -2.0, 3.0]), np.array([10, 10, 10]))
    with pytest.raises(ValueError, match="nobs must be positive"):
        effectsize_oneway(means, np.array([1.0, 2.0, 3.0]), np.array([10, -1, 10]))


@pytest.mark.parametrize("use_var", ["equal", "unequal", "bf"])
def test_effectsize_oneway_list_inputs(use_var):
    # vars_ and nobs are converted to arrays like means
    means = [1.0, 2.0, 3.0]
    vars_ = [1.0, 2.0, 3.0]
    nobs = [10, 12, 14]
    expected = effectsize_oneway(
        np.array(means), np.array(vars_), np.array(nobs), use_var=use_var
    )
    assert_allclose(effectsize_oneway(means, vars_, nobs, use_var=use_var), expected)
    # balanced groups
    expected = effectsize_oneway(np.array(means), np.array(vars_), 10, use_var=use_var)
    assert_allclose(effectsize_oneway(means, vars_, [10], use_var=use_var), expected)

    with pytest.raises(ValueError, match="vars_ must be non-negative"):
        effectsize_oneway(means, [1.0, -2.0, 3.0], nobs, use_var=use_var)
    with pytest.raises(ValueError, match="nobs must be positive"):
        effectsize_oneway(means, vars_, [10, -1, 10], use_var=use_var)


# R 4.6.2
# > y <- c(4.1, 3.3, 5.0, 2.8, 4.4, 3.9, 5.6, 4.8, 3.1, 4.0, 6.2, 5.1, 4.7,
# +        3.6, 5.9, 4.3)
# > g <- c("z", "x", "y", "z", "x", "y", "z", "x", "y", "z", "x", "y", "x",
# +        "x", "y", "z")
# > oneway.test(y ~ g, var.equal = FALSE)  # use_var="unequal"
# > oneway.test(y ~ g, var.equal = TRUE)  # use_var="equal"
ONEWAY_LONG_Y = [4.1, 3.3, 5.0, 2.8, 4.4, 3.9, 5.6, 4.8, 3.1, 4.0, 6.2, 5.1, 4.7]
ONEWAY_LONG_Y += [3.6, 5.9, 4.3]
ONEWAY_LONG_G = list("zxyzxyzxyzxyxxyz")
ONEWAY_LONG_R = {
    "unequal": [0.236258097451707, 2, 8.448180202459019, 0.794623011663240],
    "equal": [0.248154981549815, 2, 13, 0.783851880358720],
}


@pytest.mark.parametrize("use_var", ["unequal", "equal"])
@pytest.mark.parametrize(
    "container",
    ["list", "tuple", "series", "frame", "column", "list groups"],
)
def test_anova_oneway_long_format_containers(use_var, container):
    # groups given means long format, data was indexed with the boolean
    # group masks and only worked for a 1-d ndarray or Series
    y, g = ONEWAY_LONG_Y, np.array(ONEWAY_LONG_G)
    data = {
        "list": y,
        "tuple": tuple(y),
        "series": pd.Series(y),
        "frame": pd.DataFrame({"y": y}),
        "column": np.array(y)[:, None],
        "list groups": np.array(y),
    }[container]
    groups = list(g) if container == "list groups" else g
    res = anova_oneway(data, groups=groups, use_var=use_var)
    assert_allclose(
        [res.statistic, *res.df, res.pvalue], ONEWAY_LONG_R[use_var], rtol=1e-12
    )
    # samples in the order of the sorted labels x, y, z
    assert_equal(res.nobs, [6, 5, 5])

    res_eq = equivalence_oneway(data, 0.5, groups=groups, use_var=use_var)
    assert_allclose(res_eq.f_stat, ONEWAY_LONG_R[use_var][0], rtol=1e-12)


def test_anova_oneway_long_format_index_alignment():
    # a Series or one-column DataFrame aligns with a Series of groups on the
    # index, the order of the rows does not matter
    y, g = ONEWAY_LONG_Y, ONEWAY_LONG_G
    index = np.arange(100, 116)
    groups = pd.Series(g, index=index).iloc[::-1]
    expected = ONEWAY_LONG_R["unequal"]
    for data in [pd.Series(y, index=index), pd.DataFrame({"y": y}, index=index)]:
        res = anova_oneway(data, groups=groups)
        assert_allclose([res.statistic, *res.df, res.pvalue], expected, rtol=1e-12)


@pytest.mark.parametrize("use_var", ["unequal", "equal", "bf"])
def test_anova_oneway_wide_dataframe(use_var):
    # groups None and a DataFrame: one sample per column, the columns were
    # iterated as labels and raised
    from scipy import stats

    rng = np.random.default_rng(3984521)
    values = rng.standard_normal((12, 3)) * [1.0, 2.0, 0.5] + [0.0, 0.5, 0.2]
    data = pd.DataFrame(values, columns=["c", "a", "b"])
    res = anova_oneway(data, use_var=use_var)
    res_list = anova_oneway(list(values.T), use_var=use_var)
    assert_allclose(res.statistic, res_list.statistic, rtol=1e-13)
    assert_allclose(res.pvalue, res_list.pvalue, rtol=1e-13)
    assert_allclose(res.means, values.mean(0), rtol=1e-13)
    if use_var == "equal":
        res_sp = stats.f_oneway(*values.T)
        assert_allclose([res.statistic, res.pvalue], res_sp, rtol=1e-12)


def test_anova_oneway_long_format_two_columns_raises():
    data = pd.DataFrame({"y": ONEWAY_LONG_Y, "z": ONEWAY_LONG_Y})
    with pytest.raises(ValueError, match="data is required to have ndim 1"):
        anova_oneway(data, groups=ONEWAY_LONG_G)


def test_equivalence_oneway_nonpositive_margin_raises():
    rs = np.random.RandomState(3654365799)
    g = [rs.standard_normal(30), rs.standard_normal(30), rs.standard_normal(30)]

    # a non-positive equivalence margin makes the null hypothesis
    # degenerate (noncentrality clipped to 0) and previously returned a
    # p-value identical to margin=0 without an error
    with pytest.raises(ValueError, match="equiv_margin must be positive"):
        equivalence_oneway(g, equiv_margin=-1.0)
    with pytest.raises(ValueError, match="equiv_margin must be positive"):
        equivalence_oneway(g, equiv_margin=0.0)

    # valid margins keep working
    res = equivalence_oneway(g, equiv_margin=0.5)
    assert 0 <= res.pvalue <= 1


@pytest.mark.parametrize("margin_type", ["f2", "wellek"])
@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_equivalence_oneway_margin_array_like(margin_type, container):
    # equiv_margin is array_like, a list or tuple raised TypeError
    rng = np.random.default_rng(3654365)
    g = [rng.standard_normal(n) for n in (20, 25, 30)]
    margins = [0.2, 0.5]
    res = equivalence_oneway(g, container(margins), margin_type=margin_type)
    for i, margin in enumerate(margins):
        res_i = equivalence_oneway(g, margin, margin_type=margin_type)
        assert_allclose(res.pvalue[i], res_i.pvalue, rtol=1e-13)
        assert_allclose(res.crit_f[i], res_i.crit_f, rtol=1e-13)
        assert_allclose(res.crit_es[i], res_i.crit_es, rtol=1e-13)
        assert_equal(res.reject[i], res_i.reject)
    assert_allclose(res.statistic, res_i.statistic, rtol=1e-13)

    nobs = np.array([20, 25, 30])
    res_g = equivalence_oneway_generic(
        res_i.f_stat, 3, nobs, container(margins), res_i.df, margin_type=margin_type
    )
    assert_allclose(res_g.pvalue, res.pvalue, rtol=1e-13)


@pytest.mark.parametrize("alpha", [0, 1, 1.5, -0.05])
def test_equivalence_oneway_alpha_out_of_range(alpha):
    # alpha outside (0, 1) returned nan critical values and power silently
    nobs = np.array([20, 25, 30])
    with pytest.raises(ValueError, match="alpha must be in the range"):
        equivalence_oneway_generic(2.0, 3, nobs, 0.5, (2, 72), alpha=alpha)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        power_equivalence_oneway(0.01, 0.1, 75, n_groups=3, alpha=alpha)
    # the critical value is the alpha quantile of the noncentral F
    # distribution at the margin, nc = nobs_t * margin
    from scipy import special

    res = equivalence_oneway_generic(2.0, 3, nobs, 0.5, (2, 72), alpha=0.1)
    assert_allclose(special.ncfdtr(2, 72, 75 * 0.5, res.crit_f), 0.1, rtol=1e-8)


def test_confint_effectsize_oneway_invalid_nobs_raises():
    # a negative nobs previously produced a negative f2 bound silently
    with pytest.raises(ValueError, match="nobs must be positive"):
        smo.confint_effectsize_oneway(2.0, (3, 57), nobs=-5)
    with pytest.raises(ValueError, match="nobs must be positive"):
        smo.confint_effectsize_oneway(2.0, (3, 57), nobs=0)


def test_confint_effectsize_oneway_zero_lower_limit():
    # The lower confidence limit of the noncentrality is zero if the p-value
    # of the F test is above alpha / 2. The conversion to eta2 divided by
    # zero (RuntimeWarning, ZeroDivisionError for a Python float).
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = smo.confint_effectsize_oneway(2.0, (3, 57))
    assert_equal(res.ci_nc[0], 0)
    assert_equal(res.f2[0], 0)
    assert_equal(res.eta2[0], 0)
    # the upper limit: eta2 = f2 / (1 + f2) with f2 = nc / nobs, nobs = 61
    f2_upp = res.ci_nc[1] / 61
    assert_allclose(res.f2[1], f2_upp, rtol=1e-13)
    assert_allclose(res.eta2[1], f2_upp / (1 + f2_upp), rtol=1e-13)

    for f2 in [0.0, 0, [0.0, 0.25], (0.0, 0.25)]:
        res = smo.convert_effectsize_fsqu(f2=f2)
        assert_allclose(res.eta2, np.array([0.0, 0.2])[: np.size(f2)], rtol=1e-13)
    # eta2 = 1 is an infinite f2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = smo.convert_effectsize_fsqu(eta2=[0.2, 1.0])
    assert_allclose(res.f2, [0.25, np.inf], rtol=1e-13)
    res = smo.convert_effectsize_fsqu(eta2=1)
    assert_equal(res.f2, np.inf)


@pytest.mark.parametrize("use_var", ["unequal", "equal", "bf"])
@pytest.mark.parametrize("nobs", [np.array([10, 12, 14, 9]), 11])
def test_effectsize_oneway_scalar_vars(use_var, nobs):
    # A scalar vars_ is the variance of all samples and use_var is ignored.
    # "bf" divided by zero for a scalar. With the same variance in all samples
    # the three effect sizes are the weighted sum of squares of the means
    # divided by var * nobs_total.
    means = np.array([1.0, 2.0, 4.0, 3.0])
    var = 2.5
    n = np.ones(4) * nobs
    mean_w = (n * means).sum() / n.sum()
    expected = (n * (means - mean_w) ** 2).sum() / (var * n.sum())
    es = effectsize_oneway(means, var, nobs, use_var=use_var)
    assert_allclose(es, expected, rtol=1e-12)
    es_vector = effectsize_oneway(means, np.full(4, var), nobs, use_var=use_var)
    assert_allclose(es_vector, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "variances",
    [2.5, np.float64(2.5), [2.5], np.full(4, 2.5)],
    ids=["float", "float64", "list", "ndarray"],
)
def test_anova_generic_bf_scalar_variance(variances):
    # A scalar is the variance of all samples. "bf" raised AttributeError for
    # a float and divided by zero (df_num = inf) for a numpy scalar. With the
    # same variance s2 in all samples the Brown-Forsythe statistic is the
    # standard F statistic, df_num = k - 1 and
    # df_denom = (k - 1)**2 / sum((1 - n_i / n)**2 / (n_i - 1))
    from scipy import stats

    means = np.array([1.0, 2.0, 4.0, 3.0])
    nobs = np.array([10, 12, 14, 9])
    k, n = 4, nobs.sum()
    mean_w = nobs @ means / n
    f_stat = (nobs * (means - mean_w) ** 2).sum() / (k - 1) / 2.5
    df_denom = (k - 1) ** 2 / ((1 - nobs / n) ** 2 / (nobs - 1)).sum()
    res = anova_generic(means, variances, nobs, use_var="bf")
    assert_allclose(res.statistic, f_stat, rtol=1e-13)
    assert_allclose(res.df, (k - 1, df_denom), rtol=1e-13)
    assert_allclose(res.pvalue, stats.f.sf(f_stat, k - 1, df_denom), rtol=1e-12)
    assert_allclose(res.pvalue2, res.pvalue, rtol=1e-12)
    # the standard F test has the same statistic
    res_equal = anova_generic(means, variances, nobs, use_var="equal")
    assert_allclose(res_equal.statistic, f_stat, rtol=1e-13)


@pytest.mark.parametrize("use_var", ["unequal", "equal", "bf"])
def test_anova_generic_lists(use_var):
    # means and nobs were documented as ndarray and lists raised
    # AttributeError, a list of variances raised TypeError with "bf"
    means = [1.0, 2.0, 4.0, 3.0]
    variances = [1.0, 2.0, 2.5, 4.0]
    nobs = [10, 12, 14, 9]
    res = anova_generic(means, variances, nobs, use_var=use_var)
    # the same as the oneway Anova of the samples with these statistics
    rng = np.random.default_rng(8723155)
    data = []
    for m, v, n in zip(means, variances, nobs, strict=True):
        x = rng.standard_normal(n)
        data.append(m + np.sqrt(v) * (x - x.mean()) / x.std(ddof=1))
    res_data = anova_oneway(data, use_var=use_var)
    assert_allclose(res.statistic, res_data.statistic, rtol=1e-12)
    assert_allclose(res.pvalue, res_data.pvalue, rtol=1e-12)
    assert_allclose(res.df, res_data.df, rtol=1e-12)


@pytest.mark.parametrize("center", [1, np.int64(1), np.float32(1.0)])
def test_scale_transform_numeric_center(center):
    x = np.array([[0.5, 2.0], [1.5, -1.0], [4.0, 1.0]])
    assert_allclose(scale_transform(x, center=center), np.abs(x - 1.0), rtol=1e-15)


@pytest.mark.parametrize("center", [True, 1 + 0j], ids=["bool", "complex"])
def test_scale_transform_center_not_a_number(center):
    # a bool and a complex number were accepted as numbers (numbers.Number)
    with pytest.raises(ValueError, match="center should be"):
        scale_transform(np.array([0.5, 1.5, 4.0]), center=center)


# R 4.5.3, ICC 2.4.0, ICCest(x, y, CI.type = "THD"), and anova(aov(y ~ x)),
# see results/icc_oneway.R
icc_data = {
    "unbalanced": (
        [5.1, 4.8, 6.0, 7.2, 6.9, 7.5, 7.0, 3.9, 4.4, 4.1, 5.5, 5.9, 6.2, 5.0,
         5.3, 8.1, 7.7],
        [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6],
    ),
    "single": (
        [2.3, 2.9, 2.6, 4.1, 3.8, 1.7, 2.2, 2.0, 1.5, 3.3],
        ["a", "a", "a", "b", "b", "c", "c", "c", "c", "d"],
    ),
    "negative": (
        [1.0, 3.0, 2.1, 1.1, 2.9, 2.0, 0.9, 3.1, 1.9, 1.0, 3.0, 2.0],
        [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
    ),
    "balanced": (
        [9, 2, 5, 8, 6, 1, 3, 2, 8, 4, 6, 8, 7, 1, 2, 6, 10, 5, 6, 9, 6, 2,
         4, 7],
        np.repeat(np.arange(6), 4),
    ),
}

icc_results = {
    "unbalanced": {
        "icc": 0.92993136680221,
        "conf_int": (0.750810057797512, 0.98890796276468),
        "var_between": 1.79570409982175,
        "var_within": 0.13530303030303,
        "k0": 2.8,
        "statistic": 38.1608194453593,
        "pvalue": 1.37837676471408e-06,
        "df": (5, 11),
    },
    "single": {
        "icc": 0.910488156130506,
        "conf_int": (0.540825995987838, 0.993620965327198),
        "var_between": 0.873071428571428,
        "var_within": 0.0858333333333333,
        "k0": 2.33333333333333,
        "statistic": 24.7339805825243,
        "pvalue": 0.000889806399896639,
        "df": (3, 6),
    },
    "negative": {
        "icc": -0.498346196251378,
        "conf_int": (-0.499694367927055, -0.476307566707531),
        "var_between": -0.334814814814815,
        "var_within": 1.00666666666667,
        "k0": 3.0,
        "statistic": 0.00220750551876387,
        "pvalue": 0.99984412259272,
        "df": (3, 8),
    },
    # irr 0.85, icc(ratings, model = "oneway") gives the same values
    "balanced": {
        "icc": 0.165741768405475,
        "conf_int": (-0.132932324874751, 0.722560062328121),
        "var_between": 1.24444444444444,
        "var_within": 6.26388888888889,
        "k0": 4.0,
        "statistic": 1.79467849223947,
        "pvalue": 0.16476880834464,
        "df": (5, 18),
    },
}


def _icc_groups(y, g):
    y, g = np.asarray(y, dtype=float), np.asarray(g)
    return [y[g == u] for u in np.unique(g)]


class TestIccOneway:
    @pytest.mark.parametrize("name", list(icc_data))
    @pytest.mark.parametrize("layout", ["long", "list", "pandas"])
    def test_r(self, name, layout):
        y, g = icc_data[name]
        if layout == "long":
            res = icc_oneway(y, g)
        elif layout == "list":
            res = icc_oneway(_icc_groups(y, g))
        else:
            index = np.arange(100, 100 + len(y))
            res = icc_oneway(pd.Series(y, index=index), pd.Series(g, index=index))
        expected = icc_results[name]
        for key in ["icc", "var_between", "var_within", "k0", "statistic"]:
            assert_allclose(getattr(res, key), expected[key], rtol=1e-12, err_msg=key)
        assert_allclose(res.conf_int, expected["conf_int"], rtol=1e-12)
        assert_allclose(res.pvalue, expected["pvalue"], rtol=1e-10)
        assert_equal(res.df, expected["df"])
        assert_equal(res.n_groups, expected["df"][0] + 1)
        assert_equal(res.nobs_total, len(y))
        assert res.conf_int[0] <= res.icc <= res.conf_int[1]

    def test_r_alpha(self):
        # R ICCest(x, y, alpha = 0.1, CI.type = "THD"), see results/icc_oneway.R
        y, g = icc_data["unbalanced"]
        res = icc_oneway(y, g, alpha=0.1)
        assert_allclose(
            res.conf_int, (0.795781957188481, 0.984556601633216), rtol=1e-12
        )
        assert_equal(res.alpha, 0.1)

    @pytest.mark.parametrize("layout", ["array", "frame"])
    def test_wide(self, layout):
        # one row for each group, as the ratings matrix of irr::icc
        y, _ = icc_data["balanced"]
        ratings = np.reshape(y, (6, 4))
        if layout == "frame":
            ratings = pd.DataFrame(ratings, columns=list("abcd"))
        res = icc_oneway(ratings)
        expected = icc_results["balanced"]
        assert_allclose(res.icc, expected["icc"], rtol=1e-12)
        assert_allclose(res.conf_int, expected["conf_int"], rtol=1e-12)
        assert_equal(res.df, expected["df"])

    @pytest.mark.parametrize("seed", range(20))
    def test_anova_and_invariance(self, seed):
        # the F test is the equal variance oneway Anova, and the results do
        # not depend on the order of the groups or on a linear transformation
        # anova_oneway needs two observations in each group for the variances
        rng = np.random.default_rng(seed)
        n_groups = rng.integers(2, 8)
        nobs = rng.integers(2, 6, size=n_groups)
        effects = rng.normal(scale=rng.uniform(0, 2), size=n_groups)
        data = [e + rng.normal(size=n) for e, n in zip(effects, nobs, strict=True)]
        res = icc_oneway(data, alpha=0.1)
        res_anova = anova_oneway(data, use_var="equal")
        assert_allclose(res.statistic, res_anova.statistic, rtol=1e-12)
        assert_allclose(res.pvalue, res_anova.pvalue, rtol=1e-10)

        res2 = icc_oneway([3 * x - 7 for x in data[::-1]], alpha=0.1)
        # atol because the correlation and the limits can be close to zero,
        # where the rounding errors of the transformed data dominate
        assert_allclose(res2.icc, res.icc, rtol=1e-10, atol=1e-12)
        assert_allclose(res2.conf_int, res.conf_int, rtol=1e-10, atol=1e-12)
        assert_allclose(res2.statistic, res.statistic, rtol=1e-10)

        assert res.conf_int[0] <= res.icc <= res.conf_int[1]
        res_wide = icc_oneway(data, alpha=0.01)
        assert res_wide.conf_int[0] <= res.conf_int[0]
        assert res_wide.conf_int[1] >= res.conf_int[1]

    @pytest.mark.parametrize("value", [0.1, 1.0, 1e-8])
    def test_no_within_variation(self, value):
        # the group means of equal values like 0.1 have rounding errors
        data = [[value] * 3, [2 * value] * 4, [value] * 2, [3 * value]]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = icc_oneway(data)
        assert_equal(res.icc, 1)
        assert_equal(res.conf_int, (1, 1))
        assert_equal(res.statistic, np.inf)
        assert_equal(res.pvalue, 0)
        assert_equal(res.var_within, 0)
        # group means v, 2 v, v and 3 v with sizes 3, 4, 2 and 1: the mean
        # square between groups is 4.4 v**2 / 3 and k0 = (10 - 30 / 10) / 3
        assert_allclose(res.k0, 7 / 3, rtol=1e-12)
        assert_allclose(res.var_between, 4.4 / 7 * value**2, rtol=1e-12)

    @pytest.mark.parametrize("value", [0.1, 1.0, -3.7])
    def test_constant(self, value):
        data = [[value] * 3, [value] * 2, [value] * 4]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = icc_oneway(data)
        for key in ["icc", "statistic", "pvalue"]:
            assert np.isnan(getattr(res, key)), key
        assert np.isnan(res.conf_int).all()
        assert_equal(res.var_between, 0)
        assert_equal(res.var_within, 0)

    @pytest.mark.parametrize(
        "data, groups, match",
        [
            ([[1.0, 2.0, 3.0]], None, "two groups"),
            ([1.0, 2.0, 3.0], [1, 1, 1], "two groups"),
            ([[1.0], [2.0], [3.0]], None, "two or more"),
            ([[1.0, 2.0], []], None, "at least one observation"),
            ([[1.0, np.nan], [2.0, 3.0]], None, "finite"),
            ([[1.0, np.inf], [2.0, 3.0]], None, "finite"),
            ([[[1.0, 2.0]], [[2.0, 3.0]]], None, "ndim 1"),
            ([1.0, 2.0, 3.0], [1, 2], "same length"),
            ([[1.0, 2.0], [2.0, 3.0]], [1, 2], "ndim 1"),
            ([1.0, 2.0, 3.0, 4.0], [[1, 1], [2, 2]], "ndim 1"),
            ([1.0, 2.0, 3.0, 4.0], [1, 1, np.nan, 2], "missing"),
            ([1.0, 2.0, 3.0, 4.0], ["a", "a", None, "b"], "missing"),
            ([1.0, 2.0, 3.0, 4.0], pd.Series(["a", "a", None, "b"]), "missing"),
        ],
    )
    def test_errors(self, data, groups, match):
        with pytest.raises(ValueError, match=match):
            icc_oneway(data, groups)

    @pytest.mark.parametrize("alpha", [0, 1, -0.1, np.nan])
    def test_alpha(self, alpha):
        with pytest.raises(ValueError, match="alpha"):
            icc_oneway([[1.0, 2.0], [3.0, 5.0]], alpha=alpha)


def _data_with_missing():
    rs = np.random.default_rng(20261201)
    groups = np.repeat([0, 1, 2], 10)
    df = pd.DataFrame({"y": rs.standard_normal(30) + 0.5 * groups, "g": groups})
    df.loc[[3, 17], "y"] = np.nan
    return df


@pytest.mark.parametrize("func", ["anova_oneway", "equivalence_oneway"])
def test_oneway_groups_superset_deprecated(func):
    df = _data_with_missing()
    complete = df.dropna()
    if func == "anova_oneway":

        def test(data, groups):
            return anova_oneway(data, groups)

    else:

        def test(data, groups):
            return equivalence_oneway(data, 0.5, groups=groups)

    match = f"deprecated in {func} and will raise a ValueError"
    with pytest.warns(FutureWarning, match=match) as record:
        res = test(df["y"].dropna(), df["g"])
    assert len(record) == 1
    expected = test(complete["y"].to_numpy(), complete["g"].to_numpy())
    assert_allclose(res.statistic, expected.statistic, rtol=1e-13)
    assert_allclose(res.pvalue, expected.pvalue, rtol=1e-13)


@pytest.mark.parametrize(
    "case",
    [
        "default index",
        "nan in data",
        "nan in groups",
        "group without data",
        "other labels",
        "duplicate labels",
        "scale test",
    ],
)
def test_oneway_groups_superset_raises(case):
    df = _data_with_missing()
    data, groups = df["y"].dropna(), df["g"]
    test = anova_oneway
    if case == "default index":
        data = data.reset_index(drop=True)
    elif case == "nan in data":
        data = df["y"].iloc[1:]
    elif case == "nan in groups":
        groups = groups.astype(float).where(groups.index != 3)
    elif case == "group without data":
        data = data.loc[:19]
    elif case == "other labels":
        data = data.set_axis(data.index + 5)
    elif case == "duplicate labels":
        data = data.set_axis(data.index.where(data.index != 5, 4))
    else:
        test = smo.test_scale_oneway
    with pytest.raises(ValueError, match="elements and groups has"):
        test(data, groups=groups)


@pytest.mark.parametrize("variances", [[1.0, 2.0, 1.5], 1.5])
def test_effectsize_oneway_empty_sample_deprecated(variances):
    means = [1.0, 2.0, 1.5]
    with pytest.warns(FutureWarning, match="nobs=0"):
        res = effectsize_oneway(means, variances, [10, 12, 0])
    kept = variances if np.isscalar(variances) else variances[:2]
    expected = effectsize_oneway(means[:2], kept, [10, 12])
    assert_allclose(res, expected, rtol=1e-13)


@pytest.mark.parametrize(
    "nobs, variances, use_var",
    [
        ([10, 12, 0], [1.0, 2.0, 1.5], "equal"),
        ([10, 12, 0], [1.0, 2.0, 1.5], "bf"),
        ([10, 12, 0], [1.0, 2.0, 0.0], "unequal"),
        ([[0], [10], [12]], [1.0, 2.0, 1.5], "unequal"),
        (pd.DataFrame({"nobs": [0, 10, 12]}), [1.0, 2.0, 1.5], "unequal"),
        ([0, 10, 12], [[1.0], [2.0], [3.0]], "unequal"),
        ([10, -12, 0], [1.0, 2.0, 1.5], "unequal"),
        ([0, 0, 0], [1.0, 2.0, 1.5], "unequal"),
        (0, [1.0, 2.0, 1.5], "unequal"),
    ],
)
def test_effectsize_oneway_empty_sample_raises(nobs, variances, use_var):
    with pytest.raises(ValueError, match="nobs must be positive"):
        effectsize_oneway([1.0, 2.0, 1.5], variances, nobs, use_var=use_var)


def test_confint_noncentrality_3d_deprecated():
    with pytest.warns(FutureWarning, match="more than two dimensions"):
        ci = confint_noncentrality(np.array([[[3.0]], [[4.0]]]), (2, 27))
    assert ci.shape == (2, 1, 2)
    for i, f_stat in enumerate([3.0, 4.0]):
        assert_allclose(ci[i, 0], confint_noncentrality(f_stat, (2, 27)), rtol=1e-12)


@pytest.mark.parametrize("df", [(2, np.array([27, 57])), (np.array([2, 3]), 27)])
def test_confint_noncentrality_3d_array_df_raises(df):
    with pytest.raises(ValueError, match="f_stat must have ndim <= 2"):
        confint_noncentrality(np.array([[[3.0]], [[4.0]]]), df)


@pytest.mark.parametrize("container", [np.array, pd.Series])
def test_confint_noncentrality_alpha_array_deprecated(container):
    alphas = [0.05, 0.1]
    with pytest.warns(FutureWarning, match="An array alpha"):
        ci = confint_noncentrality(3.0, (2, 27), alpha=container(alphas))
    assert ci.shape == (2, 2)
    for i, alpha in enumerate(alphas):
        expected = confint_noncentrality(3.0, (2, 27), alpha=alpha)
        assert_allclose(ci[:, i], expected, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_confint_noncentrality_alpha_array_low_precision(dtype):
    alphas = np.array([0.05, 0.001, 1e-8], dtype=dtype)
    alphas = alphas[alphas > 0]
    with pytest.warns(FutureWarning, match="An array alpha"):
        ci = confint_noncentrality(20.0, (2, 27), alpha=alphas)
    for i, alpha in enumerate(alphas):
        expected = confint_noncentrality(20.0, (2, 27), alpha=float(alpha))
        assert_allclose(ci[:, i], expected, rtol=1e-12)


@pytest.mark.parametrize(
    "f_stat, alpha, error",
    [
        (np.array([3.0, 4.0]), np.array([0.05, 0.1]), TypeError),
        (3.0, [0.05, 0.1], TypeError),
        (3.0, np.array([0.05, 1.5]), ValueError),
        (3.0, np.array([0.0, 0.1]), ValueError),
    ],
)
def test_confint_noncentrality_alpha_array_raises(f_stat, alpha, error):
    with pytest.raises(error, match="alpha must be"):
        confint_noncentrality(f_stat, (2, 27), alpha=alpha)


def test_confint_noncentrality_alpha_one_deprecated():
    with pytest.warns(FutureWarning, match="alpha=1 is deprecated"):
        ci = confint_noncentrality(3.0, (2, 27), alpha=1)
    assert_allclose(ci, special.ncfdtrinc(2, 27, 0.5, 3.0), rtol=1e-12)


def test_confint_effectsize_oneway_nobs_column_deprecated():
    f_stat, nobs = np.array([[3.0], [4.0]]), np.array([[30], [60]])
    with (
        pytest.warns(FutureWarning, match="An array nobs"),
        np.errstate(divide="ignore"),
    ):
        res = confint_effectsize_oneway(f_stat, (2, 27), nobs=nobs)
    for i in range(2):
        with np.errstate(divide="ignore"):
            expected = confint_effectsize_oneway(
                float(f_stat[i, 0]), (2, 27), nobs=int(nobs[i, 0])
            )
        assert_allclose(res.f2[i], expected.f2, rtol=1e-12)


def test_confint_effectsize_oneway_df_column():
    # the default nobs is df1 + df2 + 1 of each row
    f_stat, df2 = np.array([[3.0], [4.0]]), np.array([[27], [57]])
    with warnings.catch_warnings(), np.errstate(divide="ignore"):
        warnings.simplefilter("error", FutureWarning)
        res = confint_effectsize_oneway(f_stat, (2, df2))
        for i in range(2):
            expected = confint_effectsize_oneway(
                float(f_stat[i, 0]), (2, int(df2[i, 0]))
            )
            assert_allclose(res.f2[i], expected.f2, rtol=1e-12)


@pytest.mark.parametrize(
    "nobs, alpha",
    [
        (np.array([30, 60]), 0.05),
        (np.array([[30], [0]]), 0.05),
        (np.array([[30], [60]]), np.array([0.05, 0.1])),
    ],
)
def test_confint_effectsize_oneway_nobs_array_raises(nobs, alpha):
    with pytest.raises(TypeError, match="nobs must be float_like"):
        confint_effectsize_oneway(3.0, (2, 27), alpha=alpha, nobs=nobs)


def test_equivalence_oneway_negative_wellek_margin_deprecated():
    nobs = np.array([20, 20, 20])
    with pytest.warns(FutureWarning, match="A negative equiv_margin"):
        res = equivalence_oneway_generic(
            0.5, 3, nobs, -0.5, (2, 57), margin_type="wellek"
        )
    expected = equivalence_oneway_generic(
        0.5, 3, nobs, 0.5, (2, 57), margin_type="wellek"
    )
    assert_allclose(res.pvalue, expected.pvalue, rtol=1e-13)
    assert_allclose(res.crit_es, expected.crit_es, rtol=1e-13)


@pytest.mark.parametrize("margin, margin_type", [(-0.5, "f2"), (0, "wellek")])
def test_equivalence_oneway_margin_raises(margin, margin_type):
    with pytest.raises(ValueError, match="equiv_margin must be positive"):
        equivalence_oneway_generic(
            0.5, 3, [20, 20, 20], margin, (2, 57), margin_type=margin_type
        )
