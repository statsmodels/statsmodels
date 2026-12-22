"""
Tests for the binned chisquare test and the multinomial and ordinal helpers
in statsmodels.stats.diagnostic_gen
"""

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

import statsmodels.stats.diagnostic_gen as dia
from statsmodels.stats.nonparametric import rank_compare_2ordinal
from statsmodels.tools.sm_exceptions import ModelWarning

# binary outcome with fitted probabilities from a logistic curve
Y_BINARY = "00000000001001010000011001111011011110111101111011"
# three choices with fitted probabilities from a multinomial logit
Y_MULTI = "100201201221000000211002011212010112211120212122211201011121"


def binary_data():
    x = np.linspace(-2, 2, 50)
    prob = 1 / (1 + np.exp(-(0.3 + 1.2 * x)))
    y = np.array([int(c) for c in Y_BINARY])
    counts = np.column_stack((1 - y, y))
    expected = np.column_stack((1 - prob, prob))
    return counts, expected, prob


def multinomial_data():
    x = np.linspace(-1.5, 1.5, 60)
    linpred = np.column_stack((np.zeros(60), 0.4 * x, -0.3 + 0.8 * x))
    expected = np.exp(linpred) / np.exp(linpred).sum(1, keepdims=True)
    y = np.array([int(c) for c in Y_MULTI])
    counts = (y[:, None] == np.arange(3)).astype(int)
    return counts, expected


class TestChisquareBinning:

    def test_hosmer_lemeshow_binary(self):
        # R 4.6.2, DescTools 0.99.60
        # library(DescTools)
        # x <- seq(-2, 2, length.out = 50)
        # p <- 1 / (1 + exp(-(0.3 + 1.2 * x)))
        # y <- as.integer(strsplit(Y_BINARY, "")[[1]])
        # hl <- HosmerLemeshowTest(fit = p, obs = y, ngr = 5)$C
        # c(hl$statistic, hl$parameter, hl$p.value)
        counts, expected, prob = binary_data()
        res = dia.test_chisquare_binning(counts, expected, sort_var=prob, bins=5)
        assert_allclose(res.statistic, 3.2793783780482353, rtol=1e-12)
        assert_allclose(res.pvalue, 0.3505231187747051, rtol=1e-12)
        assert res.df == 3
        statistic, pvalue = res
        assert_allclose([statistic, pvalue], [res.statistic, res.pvalue], rtol=0)

    def test_hosmer_lemeshow_multinomial(self):
        # multinomial version of Fagerland, Hosmer and Bofin (2008), groups
        # by the quantiles of one minus the probability of the first choice
        # R 4.6.2
        # x <- seq(-1.5, 1.5, length.out = 60)
        # eta <- cbind(0, 0.4 * x, -0.3 + 0.8 * x)
        # P <- exp(eta) / rowSums(exp(eta))
        # y <- as.integer(strsplit(Y_MULTI, "")[[1]])
        # Y <- outer(y, 0:2, "==") * 1
        # s <- 1 - P[, 1]
        # grp <- cut(s, breaks = quantile(s, probs = seq(0, 1, 1 / 6)),
        #            include.lowest = TRUE)
        # O <- apply(Y, 2, function(col) tapply(col, grp, sum))
        # E <- apply(P, 2, function(col) tapply(col, grp, sum))
        # stat <- sum((O - E)^2 / E)
        # c(stat, pchisq(stat, (6 - 2) * (3 - 1), lower.tail = FALSE))
        counts, expected = multinomial_data()
        sort_var = 1 - expected[:, 0]
        res = dia.test_chisquare_binning(counts, expected, sort_var=sort_var, bins=6)
        assert_allclose(res.statistic, 11.493736887638399, rtol=1e-12)
        assert_allclose(res.pvalue, 0.17526123513737091, rtol=1e-12)
        assert res.df == 8

        # degrees of freedom of the ordinal version, (g - 2) * (c - 1) + (c - 2)
        res_ord = dia.test_chisquare_binning(
            counts, expected, sort_var=sort_var, bins=6, ordered=True
        )
        assert_allclose(res_ord.statistic, res.statistic, rtol=1e-13)
        assert res_ord.df == 9
        assert_allclose(res_ord.pvalue, stats.chi2.sf(res.statistic, 9), rtol=1e-12)

        # degrees of freedom given
        res_df = dia.test_chisquare_binning(
            counts, expected, sort_var=sort_var, bins=6, df=5, ordered=True
        )
        assert res_df.df == 5
        assert_allclose(res_df.pvalue, stats.chi2.sf(res.statistic, 5), rtol=1e-12)

    @pytest.mark.parametrize(
        "ordered, df",
        [(np.True_, 9), (1, 9), (np.False_, 8), (0, 8)],
        ids=["numpy-true", "one", "numpy-false", "zero"],
    )
    def test_ordered_bool_like(self, ordered, df):
        # numpy.True_ and 1 selected the multinomial df, (g - 2) * (c - 1),
        # instead of the ordinal df, (g - 2) * (c - 1) + (c - 2)
        counts, expected = multinomial_data()
        res = dia.test_chisquare_binning(
            counts, expected, sort_var=1 - expected[:, 0], bins=6, ordered=ordered
        )
        assert res.df == df
        assert_allclose(res.statistic, 11.493736887638399, rtol=1e-12)
        assert_allclose(res.pvalue, stats.chi2.sf(res.statistic, df), rtol=1e-12)

    def test_attributes(self):
        counts, expected = multinomial_data()
        sort_var = 1 - expected[:, 0]
        res = dia.test_chisquare_binning(
            counts, expected, sort_var=sort_var, bins=6, alpha_nc=0.1
        )
        # the bins are the sets of 10 observations with consecutive sort_var
        order = np.argsort(sort_var)
        assert len(res.indices) == 6
        for i, idx in enumerate(res.indices):
            assert_equal(np.sort(idx), np.sort(order[10 * i : 10 * (i + 1)]))
        freqs = counts[order].reshape(6, 10, 3).sum(1)
        probs = expected[order].reshape(6, 10, 3).sum(1)
        assert_allclose(res.freqs, freqs, rtol=1e-13)
        assert_allclose(res.probs, probs, rtol=1e-13)
        resid = (freqs - probs) / np.sqrt(probs)
        assert_allclose(res.resid_pearson, resid, rtol=1e-12)
        assert_allclose(res.chi2_stat_groups, (resid**2).sum(1), rtol=1e-12)
        assert_allclose(res.chi2_stat_groups.sum(), res.statistic, rtol=1e-13)
        # noncentrality: zero truncated statistic minus df, and the statistic
        # is the 5% quantile of the noncentral chisquare distribution at the
        # upper bound of the 90% confidence interval (alpha_nc=0.1)
        nc = res.noncentrality
        assert_allclose(nc.nc, max(res.statistic - 8, 0), rtol=1e-13)
        assert_allclose(nc.nc_umvue, res.statistic - 8, rtol=1e-13)
        assert_allclose(stats.ncx2.cdf(res.statistic, 8, nc.confint[1]), 0.05, rtol=1e-6)

    def test_no_sort_var(self):
        # without sort_var, the bins are consecutive observations
        counts, expected = multinomial_data()
        res = dia.test_chisquare_binning(counts, expected, bins=4)
        freqs = counts.reshape(4, 15, 3).sum(1)
        probs = expected.reshape(4, 15, 3).sum(1)
        assert_allclose(res.freqs, freqs, rtol=1e-13)
        assert_allclose(res.probs, probs, rtol=1e-13)
        stat = ((freqs - probs) ** 2 / probs).sum()
        assert_allclose(res.statistic, stat, rtol=1e-12)
        assert res.df == 4
        assert_allclose(res.pvalue, stats.chi2.sf(stat, 4), rtol=1e-12)

    @pytest.mark.parametrize("convert", ["column", "dataframe", "series", "list"])
    def test_sort_var_array_like(self, convert):
        # An (nobs, 1) sort_var raised ValueError (too many values to unpack),
        # because argsort sorted each row of the 2-dim array. The reference
        # is R's HosmerLemeshowTest, see test_hosmer_lemeshow_binary.
        counts, expected, prob = binary_data()
        sort_var = {
            "column": prob[:, None],
            "dataframe": pd.DataFrame({"prob": prob}),
            "series": pd.Series(prob, index=np.arange(100, 150)),
            "list": prob.tolist(),
        }[convert]
        res = dia.test_chisquare_binning(counts, expected, sort_var=sort_var, bins=5)
        assert_allclose(res.statistic, 3.2793783780482353, rtol=1e-12)
        assert_allclose(res.pvalue, 0.3505231187747051, rtol=1e-12)

    def test_sort_var_2d_raises(self):
        counts, expected, prob = binary_data()
        with pytest.raises(ValueError, match="sort_var"):
            dia.test_chisquare_binning(
                counts, expected, sort_var=np.column_stack((prob, prob)), bins=5
            )

    def test_expected_probabilities_rescaled(self):
        # two trials per observation and expected given as probabilities:
        # expected is rescaled to the total count, and the statistic doubles
        counts, expected, prob = binary_data()
        with pytest.warns(ModelWarning, match="rescaling"):
            res = dia.test_chisquare_binning(2 * counts, expected, sort_var=prob, bins=5)
        res_counts = dia.test_chisquare_binning(
            2 * counts, 2 * expected, sort_var=prob, bins=5
        )
        assert_allclose(res.probs, res_counts.probs, rtol=1e-13)
        assert_allclose(res.statistic, res_counts.statistic, rtol=1e-13)
        assert_allclose(res.statistic, 2 * 3.2793783780482353, rtol=1e-12)

    def test_total_counts_differ_raises(self):
        counts, expected, prob = binary_data()
        with pytest.raises(ValueError, match="total counts of expected"):
            dia.test_chisquare_binning(counts, 3 * expected, sort_var=prob, bins=5)

    @pytest.mark.parametrize("bins", [51, np.int64(51), 51.0])
    def test_bins_larger_than_nobs_raises(self, bins):
        # more bins than observations left empty bins, and the statistic and
        # p-value were nan
        counts, expected, prob = binary_data()
        msg = "bins=51.* larger than the number of observations, 50"
        with pytest.raises(ValueError, match=msg):
            dia.test_chisquare_binning(counts, expected, sort_var=prob, bins=bins)

    def test_bins_nobs_and_split_indices(self):
        # with bins equal to nobs, each observation is a bin and the statistic
        # is the sum of the Pearson chisquare terms of all observations
        counts, expected, prob = binary_data()
        res = dia.test_chisquare_binning(counts, expected, sort_var=prob, bins=50)
        stat = ((counts - expected) ** 2 / expected).sum()
        assert_allclose(res.statistic, stat, rtol=1e-12)
        assert res.df == 48
        assert_allclose(res.pvalue, stats.chi2.sf(stat, 48), rtol=1e-12)
        # an array is the indices at which the sorted observations are split,
        # as in np.array_split, not a number of bins
        res = dia.test_chisquare_binning(
            counts, expected, sort_var=prob, bins=np.array([20, 35])
        )
        order = np.argsort(prob)
        groups = [order[:20], order[20:35], order[35:]]
        freqs = np.array([counts[idx].sum(0) for idx in groups])
        probs = np.array([expected[idx].sum(0) for idx in groups])
        stat = ((freqs - probs) ** 2 / probs).sum()
        assert_allclose(res.statistic, stat, rtol=1e-12)
        assert res.df == 1


def mid_cdf_reference(prob):
    # P(x < j) + 0.5 * P(x = j) and P(x < j) - P(x > j) for x ~ prob
    k = len(prob)
    below = np.array([prob[:j].sum() for j in range(k)])
    above = np.array([prob[j + 1 :].sum() for j in range(k)])
    return below + 0.5 * prob, below - above


@pytest.mark.parametrize("as_list", [False, True])
def test_prob_larger_ordinal_choice(as_list):
    prob = np.array([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3], [0.0, 0.25, 0.75]])
    refs = [mid_cdf_reference(p) for p in prob]
    for arg, cdf_ref, r_ref in [
        (prob, [ref[0] for ref in refs], [ref[1] for ref in refs]),
        (prob[0], refs[0][0], refs[0][1]),
    ]:
        cdf_mid, r = dia.prob_larger_ordinal_choice(
            arg.tolist() if as_list else arg
        )
        assert_allclose(cdf_mid, cdf_ref, rtol=1e-13)
        assert_allclose(r, r_ref, rtol=1e-13)
    # the expected value of the residual is zero
    _, r = dia.prob_larger_ordinal_choice(prob)
    # atol: the products sum to zero
    assert_allclose((prob * r).sum(1), 0, atol=1e-15)
    # the mid cdf of a choice is prob_larger_2ordinal of a point mass at it
    cdf_mid, _ = dia.prob_larger_ordinal_choice(prob[0])
    prob1, _ = dia.prob_larger_2ordinal(np.eye(3), prob[0])
    assert_allclose(cdf_mid, prob1, rtol=1e-13)


def test_prob_larger_ordinal_choice_ndim():
    # prob with more than two dimensions raised UnboundLocalError, the
    # choices are along the last axis
    prob = np.array([[0.2, 0.4, 0.1, 0.3], [0.6, 0.1, 0.1, 0.2], [0.0, 0.25, 0.5, 0.25]])
    prob3 = np.stack((prob, prob[:, ::-1]))
    cdf_mid, r = dia.prob_larger_ordinal_choice(prob3)
    assert cdf_mid.shape == r.shape == (2, 3, 4)
    for i in range(2):
        for j in range(3):
            cdf_ref, r_ref = mid_cdf_reference(prob3[i, j])
            assert_allclose(cdf_mid[i, j], cdf_ref, rtol=1e-13)
            assert_allclose(r[i, j], r_ref, rtol=1e-13)


def test_prob_larger_2ordinal():
    probs1 = np.array([0.1, 0.2, 0.3, 0.4])
    probs2 = np.array([0.4, 0.3, 0.2, 0.1])
    prob1, prob2 = dia.prob_larger_2ordinal(probs1, probs2)
    # sum over the joint distribution of independent x1 and x2
    joint = np.outer(probs1, probs2)
    i, j = np.indices(joint.shape)
    assert_allclose(prob1, joint[i > j].sum() + 0.5 * joint[i == j].sum(), rtol=1e-13)
    assert_allclose(prob2, joint[i < j].sum() + 0.5 * joint[i == j].sum(), rtol=1e-13)
    assert_allclose(prob1 + prob2, 1, rtol=1e-13)
    # rank_compare_2ordinal with counts in these proportions
    res = rank_compare_2ordinal(100 * probs1, 100 * probs2)
    assert_allclose(prob1, res.prob1, rtol=1e-13)

    # vectorized over the leading axis, broadcast against 1-dim probs2
    prob1_2d, prob2_2d = dia.prob_larger_2ordinal(
        np.vstack((probs1, probs2)), probs2.tolist()
    )
    assert_allclose(prob1_2d, [prob1, 0.5], rtol=1e-13)
    assert_allclose(prob2_2d, [prob2, 0.5], rtol=1e-13)


@pytest.mark.parametrize("convert", ["list", "tuple", "series", "dataframe"])
def test_cov_var_multinomial_array_like(convert):
    # A list or tuple raised AttributeError in cov_multinomial and TypeError
    # in var_multinomial, a Series or DataFrame raised ValueError in
    # cov_multinomial
    probs = np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.25, 0.25, 0.0]])
    arg = {
        "list": probs[0].tolist(),
        "tuple": tuple(probs[0]),
        "series": pd.Series(probs[0]),
        "dataframe": pd.DataFrame(probs),
    }[convert]
    p = probs if convert == "dataframe" else probs[0]
    cov = dia.cov_multinomial(arg)
    assert isinstance(cov, np.ndarray)
    # diag(p) - outer(p, p) for each row of p
    cov_ref = p[..., None] * np.eye(4) - p[..., None] * p[..., None, :]
    assert_allclose(cov, cov_ref, rtol=1e-13)
    var = dia.var_multinomial(arg)
    assert_allclose(var, p * (1 - p), rtol=1e-13)
    # pandas input keeps its type and index in var_multinomial
    if convert in ("series", "dataframe"):
        assert type(var) is type(arg)
        assert var.index.equals(arg.index)


def test_cov_var_multinomial():
    probs = np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.25, 0.25, 0.0]])
    cov = dia.cov_multinomial(probs)
    assert cov.shape == (2, 4, 4)
    for p, c in zip(probs, cov, strict=True):
        assert_allclose(c, np.diag(p) - np.outer(p, p), rtol=1e-13)
    assert_allclose(
        dia.cov_multinomial(probs[0]),
        np.diag(probs[0]) - np.outer(probs[0], probs[0]),
        rtol=1e-13,
    )
    # atol: the count of all choices is fixed, rows sum to zero
    assert_allclose(cov.sum(-1), 0, atol=1e-15)
    var = dia.var_multinomial(probs)
    assert_allclose(var, probs * (1 - probs), rtol=1e-13)
    assert_allclose(var, np.diagonal(cov, axis1=1, axis2=2), rtol=1e-13)
