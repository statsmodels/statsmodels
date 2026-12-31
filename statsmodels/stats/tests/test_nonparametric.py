"""

Created on Fri Jul 05 14:05:24 2013
Aug 15 2020: add brunnermunzel, rank_compare_2indep

Author: Josef Perktold
"""


from pathlib import Path

import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_almost_equal,
    assert_approx_equal,
)
import pandas as pd
import pytest
from scipy import stats

from statsmodels.datasets import macrodata
from statsmodels.stats.contingency_tables import (
    SquareTable,
    cochrans_q,
    mcnemar,
)
from statsmodels.stats.nonparametric import (
    JonckheereTerpstraResult,
    _compute_rank_placements,
    cohensd2problarger,
    jonckheere_terpstra,
    prob_larger_continuous,
    rank_compare_2indep,
    rank_compare_2ordinal,
    rankdata_2samp,
    samplesize_rank_compare_onetail,
)
from statsmodels.stats.tests.results.results_diagnostics import r_values
from statsmodels.tools.testing import Holder


def test_mcnemar_exact():
    f_obs1 = np.array([[101, 121], [59, 33]])
    f_obs2 = np.array([[101, 70], [59, 33]])
    f_obs3 = np.array([[101, 80], [59, 33]])
    f_obs4 = np.array([[101, 30], [60, 33]])
    f_obs5 = np.array([[101, 10], [30, 33]])
    f_obs6 = np.array([[101, 10], [10, 33]])

    # vassar college online computation
    res1 = 0.000004
    res2 = 0.378688
    res3 = 0.089452
    res4 = 0.00206
    res5 = 0.002221
    res6 = 1.0
    stat = mcnemar(f_obs1, exact=True)
    assert_almost_equal([stat.statistic, stat.pvalue], [59, res1], decimal=6)
    stat = mcnemar(f_obs2, exact=True)
    assert_almost_equal([stat.statistic, stat.pvalue], [59, res2], decimal=6)
    stat = mcnemar(f_obs3, exact=True)
    assert_almost_equal([stat.statistic, stat.pvalue], [59, res3], decimal=6)
    stat = mcnemar(f_obs4, exact=True)
    assert_almost_equal([stat.statistic, stat.pvalue], [30, res4], decimal=6)
    stat = mcnemar(f_obs5, exact=True)
    assert_almost_equal([stat.statistic, stat.pvalue], [10, res5], decimal=6)
    stat = mcnemar(f_obs6, exact=True)
    assert_almost_equal([stat.statistic, stat.pvalue], [10, res6], decimal=6)


def test_mcnemar_chisquare():
    f_obs1 = np.array([[101, 121], [59, 33]])
    f_obs2 = np.array([[101, 70], [59, 33]])
    f_obs3 = np.array([[101, 80], [59, 33]])

    # > mcn = mcnemar.test(matrix(c(101, 121,  59,  33),nrow=2))
    res1 = [2.067222e01, 5.450095e-06]
    res2 = [0.7751938, 0.3786151]
    res3 = [2.87769784, 0.08981434]

    stat = mcnemar(f_obs1, exact=False)
    assert_allclose([stat.statistic, stat.pvalue], res1, rtol=1e-6)
    stat = mcnemar(f_obs2, exact=False)
    assert_allclose([stat.statistic, stat.pvalue], res2, rtol=1e-6)
    stat = mcnemar(f_obs3, exact=False)
    assert_allclose([stat.statistic, stat.pvalue], res3, rtol=1e-6)

    # test correction = False
    res1 = [2.135556e01, 3.815136e-06]
    res2 = [0.9379845, 0.3327967]
    res3 = [3.17266187, 0.07488031]

    res = mcnemar(f_obs1, exact=False, correction=False)
    assert_allclose([res.statistic, res.pvalue], res1, rtol=1e-6)
    res = mcnemar(f_obs2, exact=False, correction=False)
    assert_allclose([res.statistic, res.pvalue], res2, rtol=1e-6)
    res = mcnemar(f_obs3, exact=False, correction=False)
    assert_allclose([res.statistic, res.pvalue], res3, rtol=1e-6)


def test_symmetry_bowker():
    table = np.array(
        [0, 3, 4, 4, 2, 4, 1, 2, 4, 3, 5, 3, 0, 0, 2, 2, 3, 0, 0, 1, 5, 5, 5, 5, 5]
    ).reshape(5, 5)

    res = SquareTable(table, shift_zeros=False).symmetry()
    mcnemar5_1 = dict(
        statistic=7.001587, pvalue=0.7252951, parameters=(10,), distr="chi2"
    )
    assert_allclose(
        [res.statistic, res.pvalue],
        [mcnemar5_1["statistic"], mcnemar5_1["pvalue"]],
        rtol=1e-7,
    )

    res = SquareTable(1 + table, shift_zeros=False).symmetry()
    mcnemar5_1b = dict(
        statistic=5.355988, pvalue=0.8661652, parameters=(10,), distr="chi2"
    )
    assert_allclose(
        [res.statistic, res.pvalue],
        [mcnemar5_1b["statistic"], mcnemar5_1b["pvalue"]],
        rtol=1e-7,
    )

    table = np.array(
        [2, 2, 3, 6, 2, 3, 4, 3, 6, 6, 6, 7, 1, 9, 6, 7, 1, 1, 9, 8, 0, 1, 8, 9, 4]
    ).reshape(5, 5)

    res = SquareTable(table, shift_zeros=False).symmetry()
    mcnemar5_2 = dict(
        statistic=18.76432, pvalue=0.04336035, parameters=(10,), distr="chi2"
    )
    assert_allclose(
        [res.statistic, res.pvalue],
        [mcnemar5_2["statistic"], mcnemar5_2["pvalue"]],
        rtol=1.5e-7,
    )

    res = SquareTable(1 + table, shift_zeros=False).symmetry()
    mcnemar5_2b = dict(
        statistic=14.55256, pvalue=0.1492461, parameters=(10,), distr="chi2"
    )
    assert_allclose(
        [res.statistic, res.pvalue],
        [mcnemar5_2b["statistic"], mcnemar5_2b["pvalue"]],
        rtol=1e-7,
    )


def test_cochransq():
    # example from dataplot docs, Conovover p. 253
    # http://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/cochran.htm
    x = np.array(
        [
            [1, 1, 1],
            [1, 1, 1],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 0],
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 0],
            [0, 0, 1],
            [0, 1, 0],
            [1, 1, 1],
            [1, 1, 1],
        ]
    )
    res_qstat = 2.8
    res_pvalue = 0.246597
    res = cochrans_q(x)
    assert_almost_equal([res.statistic, res.pvalue], [res_qstat, res_pvalue])

    # equivalence of mcnemar and cochranq for 2 samples
    a, b = x[:, :2].T
    res = cochrans_q(x[:, :2])
    table = np.array([[np.sum((a == i) & (b == j)) for j in (0, 1)] for i in (0, 1)])
    res_mcnemar = mcnemar(table, exact=False, correction=False)
    assert_almost_equal(
        [res_mcnemar.statistic, res_mcnemar.pvalue], [res.statistic, res.pvalue]
    )


def test_cochransq2():
    # from an example found on web, verifies 13.286
    data = np.array(
        """
        0 0 0 1
        0 0 0 1
        0 0 0 1
        1 1 1 1
        1 0 0 1
        0 1 0 1
        1 0 0 1
        0 0 0 1
        0 1 0 0
        0 0 0 0
        1 0 0 1
        0 0 1 1""".split(),
        int,
    ).reshape(-1, 4)

    res = cochrans_q(data)
    assert_allclose([res.statistic, res.pvalue], [13.2857143, 0.00405776], rtol=1e-6)


def test_cochransq3():
    # another example compared to SAS
    # in frequency weight format
    cases = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 0],
            [1, 1, 0],
            [0, 1, 1],
            [1, 1, 1],
        ]
    )
    count = np.array([6, 2, 16, 4, 2, 6, 4, 6])
    data = np.repeat(cases, count, 0)

    res = cochrans_q(data)
    assert_allclose([res.statistic, res.pvalue], [8.4706, 0.0145], atol=5e-5)


def test_brunnermunzel_one_sided():
    # copied from scipy with adjustment
    x = [1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 4, 1, 1]
    y = [3, 3, 4, 3, 1, 2, 3, 1, 1, 5, 4]
    significant = 13

    # revere direction to match our definition
    x, y = y, x

    # Results are compared with R's lawstat package.
    u1, p1 = rank_compare_2indep(x, y).test_prob_superior(alternative="smaller")
    u2, p2 = rank_compare_2indep(y, x).test_prob_superior(alternative="larger")
    u3, p3 = rank_compare_2indep(x, y).test_prob_superior(alternative="larger")
    u4, p4 = rank_compare_2indep(y, x).test_prob_superior(alternative="smaller")

    assert_approx_equal(p1, p2, significant=significant)
    assert_approx_equal(p3, p4, significant=significant)
    assert_(p1 != p3)
    assert_approx_equal(u1, 3.1374674823029505, significant=significant)
    assert_approx_equal(u2, -3.1374674823029505, significant=significant)
    assert_approx_equal(u3, 3.1374674823029505, significant=significant)
    assert_approx_equal(u4, -3.1374674823029505, significant=significant)

    # Note: scipy and lawstat tail is reversed compared to test statistic
    assert_approx_equal(p3, 0.0028931043330757342, significant=significant)
    assert_approx_equal(p1, 0.99710689566692423, significant=significant)


def test_brunnermunzel_two_sided():
    # copied from scipy with adjustment
    x = [1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 4, 1, 1]
    y = [3, 3, 4, 3, 1, 2, 3, 1, 1, 5, 4]
    significant = 13

    # revere direction to match our definition
    x, y = y, x

    # Results are compared with R's lawstat package.
    res1 = rank_compare_2indep(x, y)
    u1, p1 = res1
    t1 = res1.test_prob_superior(alternative="two-sided")
    res2 = rank_compare_2indep(y, x)
    u2, p2 = res2
    t2 = res2.test_prob_superior(alternative="two-sided")

    assert_approx_equal(p1, p2, significant=significant)
    assert_approx_equal(u1, 3.1374674823029505, significant=significant)
    assert_approx_equal(u2, -3.1374674823029505, significant=significant)
    assert_approx_equal(p2, 0.0057862086661515377, significant=significant)

    assert_allclose(t1[0], u1, rtol=1e-13)
    assert_allclose(t2[0], u2, rtol=1e-13)
    assert_allclose(t1[1], p1, rtol=1e-13)
    assert_allclose(t2[1], p2, rtol=1e-13)


def test_rank_compare_2indep1():
    # Example from Munzel and Hauschke 2003
    # data is given by counts, expand to observations
    levels = [-2, -1, 0, 1, 2]
    new = [24, 37, 21, 19, 6]
    active = [11, 51, 22, 21, 7]
    x1 = np.repeat(levels, new)
    x2 = np.repeat(levels, active)

    # using lawstat
    # > brunner.munzel.test(xn, xa) # brunnermunzel.test(x, y)
    res2_t = Holder(
        statistic=1.1757561456582,
        df=204.2984239868,
        pvalue=0.2410606649547,
        ci=[0.4700629827705593, 0.6183882855872511],
        prob=0.5442256341789052,
    )

    res = rank_compare_2indep(x1, x2, use_t=False)
    assert_allclose(res.statistic, -res2_t.statistic, rtol=1e-13)
    assert_allclose(res.prob1, 1 - res2_t.prob, rtol=1e-13)
    assert_allclose(res.prob2, res2_t.prob, rtol=1e-13)
    tt = res.test_prob_superior()
    # TODO: return HolderTuple
    # assert_allclose(tt.statistic, res2_t.statistic)
    # TODO: check sign/direction in lawstat
    assert_allclose(tt[0], -res2_t.statistic, rtol=1e-13)

    ci = res.conf_int(alpha=0.05)
    # we compare normal confint with t confint, lower rtol
    assert_allclose(ci, 1 - np.array(res2_t.ci)[::-1], rtol=0.005)
    # test consistency of test and confint
    res_lb = res.test_prob_superior(value=ci[0])
    assert_allclose(res_lb[1], 0.05, rtol=1e-13)
    res_ub = res.test_prob_superior(value=ci[1])
    assert_allclose(res_ub[1], 0.05, rtol=1e-13)

    # test consistency of tost and confint
    # lower margin is binding, alternative larger
    res_tost = res.tost_prob_superior(ci[0], ci[1] * 1.05)
    assert_allclose(res_tost.results_larger.pvalue, 0.025, rtol=1e-13)
    assert_allclose(res_tost.pvalue, 0.025, rtol=1e-13)

    # upper margin is binding, alternative smaller
    res_tost = res.tost_prob_superior(ci[0] * 0.85, ci[1])
    assert_allclose(res_tost.results_smaller.pvalue, 0.025, rtol=1e-13)
    assert_allclose(res_tost.pvalue, 0.025, rtol=1e-13)

    # use t-distribution
    # our ranking is defined as reversed from lawstat, and BM article
    # revere direction to match our definition
    x1, x2 = x2, x1
    res = rank_compare_2indep(x1, x2, use_t=True)
    assert_allclose(res.statistic, res2_t.statistic, rtol=1e-13)
    tt = res.test_prob_superior()
    # TODO: return HolderTuple
    # assert_allclose(tt.statistic, res2_t.statistic)
    # TODO: check sign/direction in lawstat, reversed from ours
    assert_allclose(tt[0], res2_t.statistic, rtol=1e-13)
    assert_allclose(tt[1], res2_t.pvalue, rtol=1e-13)
    assert_allclose(res.pvalue, res2_t.pvalue, rtol=1e-13)
    assert_allclose(res.df, res2_t.df, rtol=1e-13)

    ci = res.conf_int(alpha=0.05)
    assert_allclose(ci, res2_t.ci, rtol=1e-11)
    # test consistency of test and confint
    res_lb = res.test_prob_superior(value=ci[0])
    assert_allclose(res_lb[1], 0.05, rtol=1e-11)
    res_ub = res.test_prob_superior(value=ci[1])
    assert_allclose(res_ub[1], 0.05, rtol=1e-11)

    # test consistency of tost and confint
    # lower margin is binding, alternative larger
    res_tost = res.tost_prob_superior(ci[0], ci[1] * 1.05)
    assert_allclose(res_tost.results_larger.pvalue, 0.025, rtol=1e-10)
    assert_allclose(res_tost.pvalue, 0.025, rtol=1e-10)

    # upper margin is binding, alternative smaller
    res_tost = res.tost_prob_superior(ci[0] * 0.85, ci[1])
    assert_allclose(res_tost.results_smaller.pvalue, 0.025, rtol=1e-10)
    assert_allclose(res_tost.pvalue, 0.025, rtol=1e-10)

    # extras
    # cohen's d
    esd = res.effectsize_normal()
    p = prob_larger_continuous(stats.norm(loc=esd), stats.norm)
    # round trip
    assert_allclose(p, res.prob1, rtol=1e-13)

    # round trip with cohen's d
    pc = cohensd2problarger(esd)
    assert_allclose(pc, res.prob1, rtol=1e-13)

    ci_tr = res.confint_lintransf(1, -1)
    assert_allclose(ci_tr, 1 - np.array(res2_t.ci)[::-1], rtol=0.005)


@pytest.mark.parametrize("column", ["count1", "count2", "both"])
def test_rank_compare_ord_column_counts(column):
    # counts in a single column, shape (k, 1), raised ValueError in
    # np.concatenate, they are the same as 1-d counts
    levels = [-2, -1, 0, 1, 2]
    new = [24, 37, 21, 19, 6]
    active = [11, 51, 22, 21, 7]
    count1 = np.array(new)[:, None] if column in ("count1", "both") else new
    count2 = np.array(active)[:, None] if column in ("count2", "both") else active
    res = rank_compare_2ordinal(count1, count2)
    # the full version with the counts expanded to observations
    res2 = rank_compare_2indep(np.repeat(levels, new), np.repeat(levels, active))
    assert_allclose(res.prob1, res2.prob1, rtol=1e-13)
    assert_allclose(res.var_prob, res2.var_prob, rtol=1e-13)
    assert_allclose(res.df, res2.df, rtol=1e-13)
    # integer counts give integer numbers of observations, as for 1-d counts
    assert (res.nobs_1, res.nobs_2) == (107, 112)
    assert np.issubdtype(np.asarray(res.nobs_1).dtype, np.integer)
    assert np.issubdtype(np.asarray(res.nobs_2).dtype, np.integer)

    # a row of counts is not squeezed
    with pytest.raises(ValueError, match="count1 is required to have ndim 1"):
        rank_compare_2ordinal(np.array(new)[None, :], active)


@pytest.mark.parametrize(
    "count1, count2", [([3, 7, 12], [5]), ([5], [3, 7, 12]), ([3, 7, 12], [5, 6])]
)
def test_rank_compare_ord_length_mismatch(count1, count2):
    # a single count was broadcast against the categories of the other sample
    # and gave prob1 = 0.5, other lengths raised a broadcasting error
    msg = (
        "count1 and count2 must have the same number of categories, got "
        f"{len(count1)} and {len(count2)}"
    )
    with pytest.raises(ValueError, match=msg):
        rank_compare_2ordinal(count1, count2)


def test_rank_compare_ord():
    # compare ordinal count version with full version
    # Example from Munzel and Hauschke 2003
    # data is given by counts, expand to observations
    levels = [-2, -1, 0, 1, 2]
    new = [24, 37, 21, 19, 6]
    active = [11, 51, 22, 21, 7]
    x1 = np.repeat(levels, new)
    x2 = np.repeat(levels, active)

    for use_t in [False, True]:
        res2 = rank_compare_2indep(x1, x2, use_t=use_t)
        res1 = rank_compare_2ordinal(new, active, use_t=use_t)
        assert_allclose(res2.prob1, res1.prob1, rtol=1e-13)
        assert_allclose(res2.var_prob, res1.var_prob, rtol=1e-13)
        s1 = str(res1.summary())
        s2 = str(res2.summary())
        assert s1 == s2


@pytest.mark.parametrize("use_t", [np.False_, 0])
def test_rank_compare_use_t_false_like(use_t):
    # conf_int checked `use_t is False`: with a false value that is not the
    # bool False, rank_compare_2indep raised TypeError (df is None) and
    # rank_compare_2ordinal used the t distribution for the interval while
    # test_prob_superior used the normal distribution
    levels = [-2, -1, 0, 1, 2]
    new = [24, 37, 21, 19, 6]
    active = [11, 51, 22, 21, 7]
    res_ord = rank_compare_2ordinal(new, active, use_t=use_t)
    # normal interval prob1 +- z * sqrt(var_prob)
    z = stats.norm.ppf(0.975)
    ci = res_ord.prob1 + np.array([-1, 1]) * z * np.sqrt(res_ord.var_prob)
    assert_allclose(res_ord.conf_int(), ci, rtol=1e-13)

    res = rank_compare_2indep(np.repeat(levels, new), np.repeat(levels, active),
                              use_t=use_t)
    assert_allclose(res.conf_int(), ci, rtol=1e-13)
    assert str(res.summary()) == str(res_ord.summary())


def test_rank_compare_vectorized():
    rs = np.random.RandomState(987126)
    x1 = rs.randint(0, 20, (50, 3))
    x2 = rs.randint(5, 25, (50, 3))
    res = rank_compare_2indep(x1, x2)
    tst = res.test_prob_superior(0.5)
    tost = res.tost_prob_superior(0.4, 0.6)

    # smoke test for summary
    res.summary()

    for i in range(3):
        res_i = rank_compare_2indep(x1[:, i], x2[:, i])
        assert_allclose(res.statistic[i], res_i.statistic, rtol=1e-14)
        assert_allclose(res.pvalue[i], res_i.pvalue, rtol=1e-14)
        assert_allclose(res.prob1[i], res_i.prob1, rtol=1e-14)

        tst_i = res_i.test_prob_superior(0.5)
        assert_allclose(tst.statistic[i], tst_i.statistic, rtol=1e-14)
        assert_allclose(tst.pvalue[i], tst_i.pvalue, rtol=1e-14)

        tost_i = res_i.tost_prob_superior(0.4, 0.6)
        assert_allclose(tost.statistic[i], tost_i.statistic, rtol=1e-14)
        assert_allclose(tost.pvalue[i], tost_i.pvalue, rtol=1e-14)


def test_rank_compare_empty_sample_raises():
    with pytest.raises(ValueError, match="one sample has zero length"):
        rank_compare_2indep([], [1.0, 2.0])
    with pytest.raises(ValueError, match="one sample has zero length"):
        rankdata_2samp([1.0, 2.0], [])


def test_rankdata_2samp():
    x1 = [3.0, 1.0, 3.0]
    x2 = [2.0, 3.0]
    rank1, rank2, ranki1, ranki2 = rankdata_2samp(x1, x2)
    # pooled sample 3, 1, 3, 2, 3: the three tied values share ranks 3 to 5
    assert_allclose(rank1, [4.0, 1.0, 4.0], rtol=1e-15)
    assert_allclose(rank2, [2.0, 4.0], rtol=1e-15)
    assert_allclose(ranki1, [2.5, 1.0, 2.5], rtol=1e-15)
    assert_allclose(ranki2, [1.0, 2.0], rtol=1e-15)


def test_rank_compare_confint_options():
    # Munzel and Hauschke 2003 example of test_rank_compare_2indep1, samples in
    # the order that matches lawstat
    # > brunner.munzel.test(xn, xa)
    ci_r = np.array([0.4700629827705593, 0.6183882855872511])
    levels = [-2, -1, 0, 1, 2]
    new = [24, 37, 21, 19, 6]
    active = [11, 51, 22, 21, 7]
    res = rank_compare_2indep(np.repeat(levels, active), np.repeat(levels, new))
    assert_allclose(res.conf_int(), ci_r, rtol=1e-11)
    # value shifts the interval
    assert_allclose(res.conf_int(value=0.5), ci_r - 0.5, rtol=1e-10)
    # the default transformation is Somers' d, 2 * prob - 1
    assert_allclose(res.confint_lintransf(), 2 * ci_r - 1, rtol=1e-10)
    # one-sided interval, an increasing transformation keeps the upper bound
    low, upp = res.conf_int(alternative="larger")
    low_d, upp_d = res.confint_lintransf(alternative="larger")
    assert_allclose(low_d, 2 * low - 1, rtol=1e-13)
    assert upp_d == np.inf

    # effectsize_normal is the inverse of cohensd2problarger
    assert_allclose(res.effectsize_normal(cohensd2problarger(0.8)), 0.8, rtol=1e-13)
    assert_allclose(
        res.effectsize_normal(prob=[0.5, 0.75]),
        [0, stats.norm.ppf(0.75) * np.sqrt(2)],
        rtol=1e-13,
        atol=1e-15,  # the effect size is zero at prob=0.5
    )

    smry = str(res.summary(xname=["drug"]))
    assert "prob(x1>x2) drug" in smry


def _jt_statistic_bruteforce(samples):
    statistic = 0.0
    for i, sample_low in enumerate(samples[:-1]):
        for sample_high in samples[i + 1 :]:
            for x_low in sample_low:
                for x_high in sample_high:
                    statistic += x_high > x_low
                    statistic += 0.5 * (x_high == x_low)
    return statistic


def test_jonckheere_terpstra_exceptions():
    samples = [
        np.array([1, 2, 2, np.nan]),
        np.array([2, 3, 4]),
        np.array([3, 4, 5, 6]),
    ]
    with pytest.raises(ValueError, match="All observations must be finite"):
        jonckheere_terpstra(samples, alternative="larger")


def test_jonckheere_terpstra_larger_matches_kendalltau():
    samples = [
        np.array([1, 2, 2, 4]),
        np.array([2, 3, 4]),
        np.array([3, 4, 5, 6]),
    ]
    res = jonckheere_terpstra(samples, alternative="larger")

    expected_stat = _jt_statistic_bruteforce(samples)
    counts = [len(sample) for sample in samples]
    group = np.repeat(np.arange(len(samples)), counts)
    pooled = np.concatenate(samples)
    expected = stats.kendalltau(
        group,
        pooled,
        method="asymptotic",
        alternative="greater",
    )
    expected_statistic = expected.statistic
    assert_allclose(res.statistic, expected_stat, rtol=1e-13)
    assert_allclose(res.tau, expected_statistic, rtol=1e-13)
    assert_allclose(res.pvalue, expected.pvalue, rtol=1e-13)


def test_jonckheere_terpstra_smaller_and_two_sided():
    samples = [
        np.array([6, 5, 4, 4]),
        np.array([4, 3, 2]),
        np.array([2, 1, 1]),
    ]
    counts = [len(sample) for sample in samples]
    group = np.repeat(np.arange(len(samples)), counts)
    pooled = np.concatenate(samples)

    res_small = jonckheere_terpstra(samples, alternative="smaller")
    expected_small = stats.kendalltau(
        group,
        pooled,
        method="asymptotic",
        alternative="less",
    )
    expected_small_statistic = expected_small.statistic
    assert_allclose(res_small.statistic, _jt_statistic_bruteforce(samples))
    assert_allclose(res_small.tau, expected_small_statistic, rtol=1e-13)
    assert_allclose(res_small.pvalue, expected_small.pvalue, rtol=1e-13)

    res_two = jonckheere_terpstra(samples, alternative="two-sided")
    expected_two = stats.kendalltau(
        group,
        pooled,
        method="asymptotic",
        alternative="two-sided",
    )
    assert_allclose(res_two.pvalue, expected_two.pvalue, rtol=1e-13)


def test_jonckheere_terpstra_known_extreme_statistic():
    samples = [np.array([1, 2]), np.array([3, 4]), np.array([5, 6])]
    res = jonckheere_terpstra(samples)

    assert_allclose(res.statistic, 12.0, rtol=1e-13)
    assert_allclose(res.mean_null, 6.0, rtol=1e-13)
    assert_(res.zstat > 0)


def test_jonckheere_terpstra_minimal_nobs():
    # Regression test for the `nobs > 2` guard in the variance formula:
    # with two singleton samples, nobs == 2 and the (nobs - 2.0) term in
    # the third variance component would divide by zero if the guard were
    # removed. counts == [1, 1] also makes that component's x0 * y0
    # numerator identically zero, so this only exercises the branch and
    # the absence of a ZeroDivisionError/NaN, not a numerically distinct
    # variance value. scipy.stats.kendalltau itself raises ZeroDivisionError
    # for n=2 (see scipy gh-21678), so the expected values here are derived
    # by hand instead of cross-checked against it.
    samples = [np.array([1.0]), np.array([2.0])]
    res = jonckheere_terpstra(samples, alternative="larger")

    assert np.isfinite(res.statistic)
    assert np.isfinite(res.var_null)
    assert np.isfinite(res.pvalue)

    assert_allclose(res.statistic, _jt_statistic_bruteforce(samples), rtol=1e-13)
    assert_allclose(res.statistic, 1.0, rtol=1e-13)
    assert_allclose(res.mean_null, 0.5, rtol=1e-13)
    assert_allclose(res.var_null, 0.25, rtol=1e-13)
    assert_allclose(res.zstat, 1.0, rtol=1e-13)
    assert_allclose(res.pvalue, stats.norm.sf(1.0), rtol=1e-13)


def test_jonckheere_terpstra_result_type():
    samples = [np.array([1, 2]), np.array([3, 4]), np.array([5, 6])]
    res = jonckheere_terpstra(samples)

    assert isinstance(res, JonckheereTerpstraResult)
    # positional unpacking follows the documented field order
    assert res[0] == res.statistic
    assert res[1] == res.pvalue
    statistic, pvalue, *_ = res
    assert statistic == res.statistic
    assert pvalue == res.pvalue


def test_jonckheere_terpstra_many_unequal_groups():
    rng = np.random.default_rng(1234)
    sizes = [2, 5, 3, 7, 4]
    samples = [rng.integers(0, 6, size=size).astype(float) for size in sizes]
    res = jonckheere_terpstra(samples, alternative="two-sided")

    expected_stat = _jt_statistic_bruteforce(samples)
    group = np.repeat(np.arange(len(samples)), sizes)
    pooled = np.concatenate(samples)
    expected = stats.kendalltau(
        group,
        pooled,
        method="asymptotic",
        alternative="two-sided",
    )

    assert res.n_groups == len(samples)
    assert res.nobs == sum(sizes)
    assert_allclose(res.statistic, expected_stat, rtol=1e-13)
    expected_statistic = expected.statistic
    assert_allclose(res.tau, expected_statistic, rtol=1e-13)
    assert_allclose(res.pvalue, expected.pvalue, rtol=1e-13)


def test_jonckheere_terpstra_stats_api_export():
    from statsmodels.stats import api as sms

    assert sms.jonckheere_terpstra is jonckheere_terpstra


@pytest.mark.parametrize(
    ("samples", "alternative", "expected_message"),
    [
        ([np.array([1, 2])], "larger", "at least two ordered samples"),
        ([np.array([]), np.array([1])], "larger", "zero length"),
        ([np.array([1]), np.array([2])], "invalid", "alternative"),
        (
            [np.array([1, 1]), np.array([1, 1])],
            "larger",
            "variance is zero",
        ),
        (
            [np.array([[1, 2], [3, 4]]), np.array([5, 6])],
            "larger",
            "one-dimensional",
        ),
    ],
)
def test_jonckheere_terpstra_invalid(samples, alternative, expected_message):
    with pytest.raises(ValueError, match=expected_message):
        jonckheere_terpstra(samples, alternative=alternative)


cases_continuous = [
    (
        # X1 and X2 continuous with no ties
        np.array([1.1, 2.2, 3.3, 4.4, 5.5]),
        np.array([6.6, 7.7, 8.8, 9.9, 10.1]),
        # Expected ranks and placements
        Holder(
            nobs_1=5,
            nobs_2=5,
            overall_ranks_pooled=np.arange(1, 11),
            overall_ranks_1=np.arange(1, 6),
            overall_ranks_2=np.arange(6, 11),
            within_group_ranks_1=np.arange(1, 6),
            within_group_ranks_2=np.arange(1, 6),
            placements_1=np.repeat(0, 5),
            placements_2=np.repeat(5, 5),
        ),
    )
]
cases_ordinal = [
    (
        # X1 and X2 with ties within a group
        np.array([1, 1, 2, 2, 3]),
        np.array([4, 5, 6, 7, 8]),
        # Expected ranks and placements
        Holder(
            nobs_1=5,
            nobs_2=5,
            # First two ties are (1+2)/2=1.5, next two are (3+4)/2=3.5
            overall_ranks_pooled=np.array([1.5, 1.5, 3.5, 3.5, 5, 6, 7, 8, 9, 10]),
            overall_ranks_1=np.array([1.5, 1.5, 3.5, 3.5, 5]),
            overall_ranks_2=np.arange(6, 11),
            within_group_ranks_1=np.array([1.5, 1.5, 3.5, 3.5, 5]),
            within_group_ranks_2=np.arange(1, 6),
            placements_1=np.repeat(0, 5),
            placements_2=np.repeat(5, 5),
        ),
    ),
    (
        # X1 and X2 with ties within and across groups
        np.array([1, 2, 2, 4, 5]),
        np.array([4, 5, 6, 7, 8]),
        # Expected ranks and placements
        Holder(
            nobs_1=5,
            nobs_2=5,
            # Ties at (2+3)/2=2.5, (4+5)/2=4.5, (6+7)/2=6.5
            # So 2 -> 2.5, 4 -> 4.5, 5 -> 6.5
            overall_ranks_pooled=np.array(
                # Sorted: 1, (2, 2), (4, 4), (5, 5),  6,  7,  8
                # From:  x1, x1, x2, x1, x2, x1, x2, x2, x2, x2
                [1, 2.5, 2.5, 4.5, 6.5, 4.5, 6.5, 8, 9, 10]
            ),
            overall_ranks_1=np.array([1, 2.5, 2.5, 4.5, 6.5]),
            overall_ranks_2=np.array([4.5, 6.5, 8, 9, 10]),
            # Ties in X1 between positions 2 and 3
            within_group_ranks_1=np.array([1, 2.5, 2.5, 4, 5]),
            # No within-group ties in X2
            within_group_ranks_2=np.arange(1, 6),
            placements_1=np.array([0, 0, 0, 4.5 - 4, 6.5 - 5]),
            placements_2=np.array([4.5 - 1, 6.5 - 2, 5, 5, 5]),
        ),
    ),
]


@pytest.mark.parametrize("test_cases", cases_continuous + cases_ordinal)
def test_compute_rank_placements(test_cases):
    """
    Test the `_compute_rank_placements` helper for
    computing ranks and placements based on two
    input samples. Data validation logic is assumed
    to be handled by the caller and is not necessary
    to test here.
    """
    x1, x2, expected_holder = test_cases
    res = _compute_rank_placements(x1, x2)
    assert_allclose(res.nobs_1, expected_holder.nobs_1)
    assert_allclose(res.nobs_2, expected_holder.nobs_2)
    assert_allclose(res.overall_ranks_pooled, expected_holder.overall_ranks_pooled)
    assert_allclose(res.overall_ranks_1, expected_holder.overall_ranks_1)
    assert_allclose(res.overall_ranks_2, expected_holder.overall_ranks_2)
    assert_allclose(res.within_group_ranks_1, expected_holder.within_group_ranks_1)
    assert_allclose(res.within_group_ranks_2, expected_holder.within_group_ranks_2)
    assert_allclose(res.placements_1, expected_holder.placements_1)
    assert_allclose(res.placements_2, expected_holder.placements_2)


@pytest.fixture
def reference_implementation_results():
    """
    Results from R's rankFD::WMWSSP function.
    """
    parent_dir = Path(__file__).resolve().parent
    results = pd.read_csv(
        parent_dir / "results/results_samplesize_rank_compare_onetail.csv"
    )
    return results


def test_samplesize_rank_compare_onetail(reference_implementation_results):
    """
    Test the `samplesize_rank_compare_onetail` function against the reference
    implementation from R's rankFD package. Examples are taken from the
    reference paper directly. The reference implementation results are
    generated using the `generate_results_samplesize_rank_compare_onetail.R`
    script.
    """
    for r_result in reference_implementation_results.to_dict("records"):
        synthetic_sample = np.array(
            r_result["synthetic_sample"].split(","), dtype=np.float64
        )
        reference_sample = np.array(
            r_result["reference_sample"].split(","), dtype=np.float64
        )
        # Convert `prop_reference` to `nobs_ratio`
        nobs_ratio = r_result["prop_reference"] / (1 - r_result["prop_reference"])
        py_result = samplesize_rank_compare_onetail(
            synthetic_sample=synthetic_sample,
            reference_sample=reference_sample,
            alpha=r_result["alpha"],
            power=r_result["power"],
            nobs_ratio=nobs_ratio,
            alternative=r_result["alternative"],
        )
        # Integers can be compared directly
        assert_allclose(
            py_result.nobs_total,
            r_result["nobs_total"],
            rtol=1e-9,
            atol=0,
        )
        assert_allclose(
            py_result.nobs_ref,
            r_result["nobs_ref"],
            rtol=1e-9,
        )
        assert_allclose(
            py_result.nobs_treat,
            r_result["nobs_treat"],
            rtol=1e-9,
        )
        assert_allclose(
            py_result.relative_effect,
            r_result["relative_effect"],
            rtol=1e-9,
            atol=0,
        )


@pytest.mark.parametrize(
    (
        "synthetic_sample, reference_sample,"
        "alpha, power, "
        "nobs_ratio, alternative, "
        "expected_exception, exception_msg"
    ),
    [
        # Invalid alpha (0 or 1 is not allowed)
        (
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            0.0,
            0.8,
            1.0,
            "two-sided",
            ValueError,
            "Alpha must be between 0 and 1",
        ),
        (
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            1.0,
            0.8,
            1.0,
            "two-sided",
            ValueError,
            "Alpha must be between 0 and 1",
        ),
        # Invalid power (0 or 1 is not allowed)
        (
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            0.05,
            0.0,
            1.0,
            "one-sided",
            ValueError,
            "Power must be between 0 and 1",
        ),
        (
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            0.05,
            1.0,
            1.0,
            "one-sided",
            ValueError,
            "Power must be between 0 and 1",
        ),
        # Invalid nobs_ratio (must be strictly positive)
        (
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            0.05,
            0.8,
            0.0,
            "one-sided",
            ValueError,
            "Ratio of reference group to treatment group must be strictly positive.",
        ),
        (
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            0.05,
            0.8,
            -1.0,
            "one-sided",
            ValueError,
            "Ratio of reference group to treatment group must be strictly positive.",
        ),
        # Invalid synthetic sample with missing values (NaN)
        (
            np.array([1, 2, np.nan]),
            np.array([1, 2, 3]),
            0.05,
            0.8,
            0.5,
            "one-sided",
            ValueError,
            (
                "All elements of `synthetic_sample` and `reference_sample`"
                " must be finite; check for missing values."
            ),
        ),
        # Empty reference sample
        (
            np.array([1, 2, 3]),
            np.array([]),
            0.05,
            0.8,
            0.5,
            "one-sided",
            ValueError,
            (
                "Both `synthetic_sample` and `reference_sample` must have"
                " at least one element"
            ),
        ),
        # Invalid alternative type
        (
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            0.05,
            0.8,
            0.5,
            False,
            TypeError,
            "alternative must be a string",
        ),
        # Invalid alternative value
        (
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            0.05,
            0.8,
            0.5,
            "invalid-alternative",
            ValueError,
            "alternative",
        ),
        # Relative effect > 0.5 but alternative is smaller
        (
            np.array([4, 5, 6]),  # Synthetic sample
            np.array([1, 2, 3]),  # Reference sample
            0.05,
            0.8,
            1.0,
            "smaller",
            ValueError,
            "Estimated relative effect is larger than 0.5",
        ),
        # Relative effect < 0.5 but alternative is larger
        (
            np.array([1, 2, 3]),  # Synthetic sample
            np.array([4, 6, 8]),  # Reference sample
            0.05,
            0.8,
            1.0,
            "larger",
            ValueError,
            "Estimated relative effect is smaller than 0.5",
        ),
        # Relative effect = 0.5
        (
            np.array([1, 2, 3 - 1e-16]),
            np.array([1, 2 + 1e-16, 3]),
            0.05,
            0.80,
            1.0,
            "two-sided",
            ValueError,
            "Estimated relative effect is effectively 0.5",
        ),
    ],
    scope="function",
)
def test_samplesize_rank_compare_onetail_invalid(
    synthetic_sample,
    reference_sample,
    alpha,
    power,
    nobs_ratio,
    alternative,
    expected_exception,
    exception_msg,
):
    """
    Test the samplesize_rank_compare_onetail function with various invalid inputs.
    """
    with pytest.raises(expected_exception, match=exception_msg):
        samplesize_rank_compare_onetail(
            synthetic_sample=synthetic_sample,
            reference_sample=reference_sample,
            alpha=alpha,
            power=power,
            nobs_ratio=nobs_ratio,
            alternative=alternative,
        )


class TestDunnTest:

    def test_dunn_basic(self):
        # Reference values from R package dunn.test (CRAN: https://cran.r-project.org/package=dunn.test)
        # Provenance:
        # Generated with R 4.4.0:
        # > library(dunn.test)
        # > x <- c(1.2, 1.4, 1.8, 2.1, 2.3, 2.4, 2.8, 3.1, 3.5, 3.9, 4.1, 4.3, 4.4, 4.6, 4.9)
        # > g <- factor(rep(c("G1", "G2", "G3"), each = 5))
        # > res <- dunn.test(x, g, method = "bonferroni")
        # > res$Z
        # [1] -1.767767 -3.535534 -1.767767
        # > res$P
        # [1] 0.07709987 0.00040695 0.07709987
        # > res$P.adjusted
        # [1] 0.2312996 0.0012209 0.2312996
        from statsmodels.stats.api import dunn_test

        g1 = [1.2, 1.4, 1.8, 2.1, 2.3]
        g2 = [2.4, 2.8, 3.1, 3.5, 3.9]
        g3 = [4.1, 4.3, 4.4, 4.6, 4.9]

        res = dunn_test(g1, g2, g3, p_adjust="bonferroni")

        expected_z = np.array([
            [0.0, -1.767767, -3.535534],
            [1.767767, 0.0, -1.767767],
            [3.535534, 1.767767, 0.0],
        ])
        assert_allclose(res.statistic.values, expected_z, atol=1e-5)

        # Unadjusted p-values
        expected_raw_p = [0.07709987, 0.00040695, 0.07709987]
        assert_allclose(
            res.comparison_table["p_value"].values, expected_raw_p, atol=1e-5
        )

        # Bonferroni-adjusted p-values (raw * 3 capped at 1.0)
        expected_bonf_p = [0.2312996, 0.0012209, 0.2312996]
        assert_allclose(
            res.comparison_table["p_value_adj"].values, expected_bonf_p, atol=1e-5
        )

        # Rejection at alpha = 0.05
        assert list(res.comparison_table["reject"].values) == [False, True, False]
        assert_allclose(res.mean_ranks.values, [3.0, 8.0, 13.0])

    def test_dunn_with_ties(self):
        # Reference values with ties from R package dunn.test
        # Provenance:
        # > library(dunn.test)
        # > x <- c(1, 2, 2, 3, 2, 3, 4, 4, 4, 5, 5, 6)
        # > g <- factor(rep(c("G1", "G2", "G3"), each = 4))
        # > res <- dunn.test(x, g, method = "holm")
        # > res$Z
        # [1] -1.197825 -2.844834 -1.647009
        # > res$P
        # [1] 0.230985 0.004443 0.099556
        from statsmodels.stats.nonparametric import dunn_test

        g1 = [1, 2, 2, 3]
        g2 = [2, 3, 4, 4]
        g3 = [4, 5, 5, 6]

        res = dunn_test(g1, g2, g3, p_adjust="holm")

        expected_z = [-1.197825, -2.844834, -1.647009]
        assert_allclose(
            res.comparison_table["z_stat"].values, expected_z, atol=1e-5
        )
        expected_raw_p = [0.230985, 0.004443, 0.099556]
        assert_allclose(
            res.comparison_table["p_value"].values, expected_raw_p, atol=1e-5
        )

    def test_dunn_calling_styles(self):
        from statsmodels.stats.api import dunn_test

        g1 = [1.2, 1.4, 1.8, 2.1, 2.3]
        g2 = [2.4, 2.8, 3.1, 3.5, 3.9]
        g3 = [4.1, 4.3, 4.4, 4.6, 4.9]

        r1 = dunn_test(g1, g2, g3)
        r2 = dunn_test([g1, g2, g3])
        r3 = dunn_test({"A": g1, "B": g2, "C": g3})
        r4 = dunn_test(pd.DataFrame({"A": g1, "B": g2, "C": g3}))
        all_vals = np.concatenate([g1, g2, g3])
        all_grps = np.repeat(["A", "B", "C"], 5)
        r5 = dunn_test(all_vals, groups=all_grps)

        # 2D numpy ndarray calling style
        arr2d = np.column_stack([g1, g2, g3])
        r6 = dunn_test(arr2d)

        assert_allclose(r1.statistic.values, r2.statistic.values)
        assert_allclose(r3.statistic.values, r4.statistic.values)
        assert_allclose(r3.statistic.values, r5.statistic.values)
        assert_allclose(r1.statistic.values, r6.statistic.values)
        assert r3.group_names == ["A", "B", "C"]
        assert r6.group_names == ["col_0", "col_1", "col_2"]

    def test_dunn_p_adjust_methods(self):
        from statsmodels.stats.api import dunn_test

        g1 = [1, 2, 3]
        g2 = [4, 5, 6]
        g3 = [7, 8, 9]

        for method in ["holm", "bonferroni", "fdr_bh", "sidak", "none", "", None]:
            res = dunn_test(g1, g2, g3, p_adjust=method)
            assert res.statistic.shape == (3, 3)
            assert res.pvalues_adjusted.shape == (3, 3)
            assert res.reject.shape == (3, 3)

    def test_dunn_alternatives(self):
        from statsmodels.stats.api import dunn_test

        g1 = [1, 2, 3]
        g2 = [4, 5, 6]
        g3 = [7, 8, 9]

        res_two = dunn_test(g1, g2, g3, alternative="two-sided")
        res_larger = dunn_test(g1, g2, g3, alternative="larger")
        res_smaller = dunn_test(g1, g2, g3, alternative="smaller")

        # In g1 vs g2, z < 0
        z12 = res_two.statistic.loc["G1", "G2"]
        assert z12 < 0
        # For z < 0: P(Z > z) > 0.5, P(Z < z) < 0.5
        assert res_larger.comparison_table.loc[0, "p_value"] > 0.5
        assert res_smaller.comparison_table.loc[0, "p_value"] < 0.5
        assert_allclose(
            res_larger.comparison_table.loc[0, "p_value"]
            + res_smaller.comparison_table.loc[0, "p_value"],
            1.0,
            atol=1e-12,
        )

    def test_dunn_summary_and_repr(self):
        from statsmodels.stats.api import dunn_test

        g1 = [1, 2, 3]
        g2 = [4, 5, 6]
        g3 = [7, 8, 9]
        res = dunn_test(g1, g2, g3)

        frame = res.summary_frame()
        assert list(frame.columns) == [
            "group1",
            "group2",
            "z_stat",
            "p_value",
            "p_value_adj",
            "reject",
        ]
        assert len(frame) == 3

        summary_table = res.summary()
        text = str(summary_table)
        assert "Dunn's Pairwise Multiple Comparisons" in text
        assert "G1 vs G2" in text
        assert "G1 vs G3" in text
        assert "G2 vs G3" in text

        # Verify __str__ and __repr__
        assert str(res) == text
        assert repr(res) == text

    def test_dunn_nan_handling(self):
        from statsmodels.stats.api import dunn_test

        # NaN in separate args
        with pytest.raises(ValueError, match="NaN or missing values"):
            dunn_test([1, 2, np.nan], [4, 5, 6])

        # NaN in 1D array with groups
        with pytest.raises(ValueError, match="NaN or missing values found in input data"):
            dunn_test([1, np.nan, 3], groups=["A", "A", "B"])

        # NaN in groups array
        with pytest.raises(ValueError, match="NaN or null values found in `groups`"):
            dunn_test([1, 2, 3], groups=["A", np.nan, "B"])

        # NaN in 2D array
        with pytest.raises(ValueError, match="NaN or missing values"):
            dunn_test(np.array([[1.0, 2.0], [np.nan, 4.0]]))

    def test_dunn_exceptions(self):
        from statsmodels.stats.api import dunn_test

        # < 2 groups
        with pytest.raises(ValueError, match="at least 2 groups"):
            dunn_test([1, 2, 3])

        # Empty group
        with pytest.raises(ValueError, match="0 observations"):
            dunn_test([1, 2], [])

        # Invalid alternative (caught by string_like)
        with pytest.raises(ValueError, match="alternative must be one of"):
            dunn_test([1, 2], [3, 4], alternative="invalid")

        # Invalid p_adjust type
        with pytest.raises(TypeError):
            dunn_test([1, 2], [3, 4], p_adjust=123)

        # Mismatched data and groups
        with pytest.raises(ValueError, match="same length"):
            dunn_test([1, 2, 3], groups=[1, 2])

        # groups with len(samples) != 1
        with pytest.raises(ValueError, match="When `groups` is provided"):
            dunn_test([1, 2], [3, 4], groups=[1, 2])

        # 2D data with groups
        with pytest.raises(ValueError, match="must both be 1-dimensional"):
            dunn_test(np.zeros((2, 2)), groups=[1, 2])

        # Invalid sample input format
        with pytest.raises(ValueError, match="Invalid sample input format"):
            dunn_test(12345)

        # list of non-arrays
        with pytest.raises(ValueError, match="at least 2 groups"):
            dunn_test([1])


def test_tost_prob_superior_r():
    # R TOSTER::brunner_munzel for each of the one-sided tests, data as in
    # test_rank_compare_2indep1. The larger p-value is that of the
    # equivalence test
    levels = [-2, -1, 0, 1, 2]
    x1 = np.repeat(levels, [24, 37, 21, 19, 6])
    x2 = np.repeat(levels, [11, 51, 22, 21, 7])
    res = rank_compare_2indep(x1, x2, use_t=True).tost_prob_superior(0.4, 0.6)
    ref = r_values("tost_prob_superior")
    for side in ("larger", "smaller"):
        one_sided = getattr(res, f"results_{side}")
        actual = (one_sided.statistic, one_sided.pvalue)
        # rtol: R computes one of the p-values as 1 - pt
        assert_allclose(actual, ref[side], rtol=1e-9)
    assert_allclose((res.statistic, res.pvalue), ref["larger"], rtol=1e-9)


@pytest.mark.parametrize("name", ["ginv", "unemp"])
@pytest.mark.parametrize(
    "alternative, alt_r",
    [("two-sided", "two.sided"), ("larger", "greater"), ("smaller", "less")],
)
def test_jonckheere_terpstra_r(name, alternative, alt_r):
    # R PMCMRplus::jonckheereTest by decade. ginv has no ties, unemp has many
    d = macrodata.load_pandas().data
    decade = d["year"].to_numpy() // 10
    y = d["unemp"].to_numpy()
    if name == "ginv":
        y = 400 * np.diff(np.log(d["realinv"].to_numpy()))
        decade = decade[1:]
    samples = [y[decade == value] for value in np.unique(decade)]
    res = jonckheere_terpstra(samples, alternative=alternative)
    ref = r_values("jonckheere_terpstra")
    assert_allclose((res.zstat, res.pvalue), ref[f"{name} {alt_r}"], rtol=1e-10)
    assert_allclose(res.statistic, ref[f"{name} J"][0], rtol=1e-14)
    zstat = (res.statistic - res.mean_null) / np.sqrt(res.var_null)
    assert_allclose(zstat, ref[f"{name} {alt_r}"][0], rtol=1e-10)
