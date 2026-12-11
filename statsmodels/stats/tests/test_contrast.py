import numpy as np
import numpy.random
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pytest

import statsmodels.stats.contrast as smc
from statsmodels.stats.contrast import Contrast


class TestContrast:
    @classmethod
    def setup_class(cls):
        rs = numpy.random.RandomState(54321)
        cls.X = rs.standard_normal((40, 10))

    def test_contrast1(self):
        term = np.column_stack((self.X[:, 0], self.X[:, 2]))
        c = Contrast(term, self.X)
        test_contrast = [[1] + [0] * 9, [0] * 2 + [1] + [0] * 7]
        assert_almost_equal(test_contrast, c.contrast_matrix)

    def test_contrast2(self):
        zero = np.zeros((40,))
        term = np.column_stack((zero, self.X[:, 2]))
        c = Contrast(term, self.X)
        test_contrast = [0] * 2 + [1] + [0] * 7
        assert_almost_equal(test_contrast, c.contrast_matrix)

    def test_contrast_1d_term(self):
        # A 1-d term is one column. The contrast of a column of the design is
        # the unit vector that selects it, and the rank is 1.
        c = Contrast(self.X[:, 4], self.X)
        # nothing is computed before the matrix is requested
        assert c.T is None
        assert c.D is None
        assert c.rank is None
        matrix = c.contrast_matrix
        assert_allclose(matrix, np.eye(10)[4], rtol=0, atol=1e-12)
        assert c.rank == 1
        assert c.T.shape == (40, 1)
        # the matrix is computed once and then reused
        assert c.contrast_matrix is matrix

    def test_contrast3(self):
        rs = np.random.RandomState(5432111)
        P = np.dot(self.X, np.linalg.pinv(self.X))
        resid = np.identity(40) - P
        noise = np.dot(resid, rs.standard_normal((40, 5)))
        term = np.column_stack((noise, self.X[:, 2]))
        c = Contrast(term, self.X)
        assert_equal(c.contrast_matrix.shape, (10,))

    # TODO: this should actually test the value of the contrast, not only its dimension

    def test_estimable(self):
        X2 = np.column_stack((self.X, self.X[:, 5]))
        Contrast(self.X[:, 5], X2)
        # TODO: I do not think this should be estimable?  isestimable correct?


def test_constraints():
    cm_ = np.eye(4, 3, k=-1)
    cpairs = np.array(
        [
            [+1.0, +0.0, 0.0],
            [+0.0, +1.0, 0.0],
            [+0.0, +0.0, 1.0],
            [-1.0, +1.0, 0.0],
            [-1.0, +0.0, 1.0],
            [+0.0, -1.0, 1.0],
        ]
    )
    c0 = smc._constraints_factor(cm_)
    assert_equal(c0, cpairs)

    c1 = smc._contrast_pairs(3, 4, 0)
    assert_equal(c1, cpairs)

    # embedded
    cpairs2 = np.array(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
        ]
    )

    c0 = smc._constraints_factor(cm_, k_params=6, idx_start=1)
    assert_equal(c0, cpairs2)

    c1 = smc._contrast_pairs(6, 4, 1)  # k_params, k_level, idx_start
    assert_equal(c1, cpairs2)

    # "pw" and "pairs" are documented aliases for "pairwise"
    assert_equal(smc._constraints_factor(cm_, comparison="pw"), cpairs)
    assert_equal(smc._constraints_factor(cm_, comparison="pairs"), cpairs)

    import pytest

    with pytest.raises(ValueError, match="comparison"):
        smc._constraints_factor(cm_, comparison="not-a-comparison")


def _kidney_ols(term="C(Weight)"):
    from statsmodels.formula.api import ols
    from statsmodels.stats.tests.test_anova import kidney_table

    # Dropping three observations makes the design unbalanced, so that the
    # pairwise differences do not all have the same standard error
    data = kidney_table.drop([0, 1, 2])
    return ols(f"np.log(Days+1) ~ C(Duration) + {term}", data).fit()


# R 4.6.2, multcomp 1.4-28, multtest 2.66.0, kidney data without the first
# three rows, Weight and Duration as factors:
# fit <- lm(log(Days + 1) ~ Duration + Weight, data = d)
# g <- glht(fit, linfct = mcp(Weight = "Tukey"))
# s <- summary(g, test = adjusted("holm"))
# s$test$coefficients; s$test$sigma; s$test$tstat; s$test$pvalues
# raw <- summary(g, test = adjusted("none"))$test$pvalues
# mt.rawp2adjp(raw, c("SidakSD", "BH"))$adjp  # rows sorted by raw p-value
# confint(g, calpha = univariate_calpha(), level = 0.95)$confint
PAIRWISE_WEIGHT_R = {
    "coef": [0.525576707194242, 1.195816552208512, 0.670239845014270],
    "std err": [0.239487873327677, 0.239487873327676, 0.228994206231912],
    "t": [2.19458588817618, 4.99322381376844, 2.92688560135661],
    "P>|t|": [3.25968984377099e-02, 6.80106634809441e-06, 5.03370018539551e-03],
    "Conf. Int. Low": [0.0452248643400621, 0.7154647093543323, 0.2109356329136183],
    "Conf. Int. Upp.": [1.00592855004842, 1.67616839506269, 1.12954405711492],
    "pvalue-h": [3.25968984377099e-02, 2.04031990442832e-05, 1.00674003707910e-02],
    "pvalue-hs": [3.25968984377099e-02, 2.04030602810601e-05, 1.00420622332346e-02],
    "pvalue-fdr_bh": [
        3.25968984377099e-02,
        2.04031990442832e-05,
        7.55055027809326e-03,
    ],
}


def _rtol(col):
    # The t quantile of older SciPy differs in the ninth digit, and the
    # lower limit 0.045 is a difference of two numbers near 0.5
    return 1e-7 if col.startswith("Conf. Int.") else 1e-10


def test_t_test_pairwise_against_r_multcomp():
    res = _kidney_ols()
    pw = smc.t_test_pairwise(res, "C(Weight)", method=["h", "hs", "fdr_bh"], alpha=0.02)
    assert isinstance(pw, smc.MultiCompResult)
    frame = pw.result_frame
    assert pw.contrast_labels == ["2-1", "3-1", "3-2"]
    assert frame.index.tolist() == pw.contrast_labels
    for col, expected in PAIRWISE_WEIGHT_R.items():
        assert_allclose(frame[col], expected, rtol=_rtol(col), err_msg=col)
    # the reject decisions are made at alpha
    for method in ["h", "hs", "fdr_bh"]:
        assert_equal(frame[f"reject-{method}"].values, frame[f"pvalue-{method}"] <= 0.02)
    assert_equal(frame["reject-h"].values, [False, True, True])

    # params: Intercept, C(Duration)[T.2], C(Weight)[T.2], C(Weight)[T.3]
    expected_contrasts = [[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, -1, 1]]
    assert_equal(pw.contrasts, expected_contrasts)
    # treatment coding of the three levels
    assert_equal(pw.term_encoding_matrix, [[0, 0], [1, 0], [0, 1]])
    assert pw.term in res.model.data.model_spec.terms


@pytest.mark.parametrize(
    "term",
    [
        "C(Weight, Treatment(3))",
        "C(Weight, Sum)",
        "C(Weight, Diff)",
        "C(Weight, Helmert)",
        "C(Weight, Poly)",
    ],
)
def test_t_test_pairwise_coding_invariant(term):
    # The differences between the levels do not depend on how the factor
    # is coded, and they are labeled by the levels in all codings
    res = _kidney_ols(term)
    pw = smc.t_test_pairwise(res, term, method="h")
    frame = pw.result_frame
    assert frame.index.tolist() == ["2-1", "3-1", "3-2"]
    for col in ["coef", "std err", "t", "P>|t|", "pvalue-h"]:
        assert_allclose(frame[col], PAIRWISE_WEIGHT_R[col], rtol=1e-10, err_msg=col)
    # the contrasts give the level differences of the coefficients
    level_means = pw.term_encoding_matrix @ res.params.values[2:]
    diff = [level_means[1] - level_means[0], level_means[2] - level_means[0]]
    diff.append(level_means[2] - level_means[1])
    assert_allclose(pw.contrasts @ res.params.values, diff, rtol=1e-10)


def test_t_test_pairwise_options():
    res = _kidney_ols()
    expected = smc.t_test_pairwise(res, "C(Weight)").result_frame
    # factor_labels only changes the labels
    pw = smc.t_test_pairwise(res, "C(Weight)", factor_labels=["A", "B", "C"])
    assert pw.contrast_labels == ["B-A", "C-A", "C-B"]
    assert_equal(pw.result_frame.values, expected.values)
    # ignore only turns off the check for interactions, a main effect is
    # unaffected
    pw = smc.t_test_pairwise(res, "C(Weight)", ignore=True)
    assert_equal(pw.result_frame.values, expected.values)
    assert_allclose(expected["pvalue-hs"], PAIRWISE_WEIGHT_R["pvalue-hs"], rtol=1e-10)

    with pytest.raises(ValueError, match="factor_labels has the wrong length"):
        smc.t_test_pairwise(res, "C(Weight)", factor_labels=["A", "B"])

    from statsmodels.formula.api import ols

    res_int = ols(
        "np.log(Days+1) ~ C(Duration) * C(Weight)", res.model.data.frame
    ).fit()
    with pytest.raises(ValueError, match="interaction effects not yet supported"):
        smc.t_test_pairwise(res_int, "C(Duration):C(Weight)")


@pytest.mark.parametrize("names", [None, ["w2", "w3", "w3-w2"]])
@pytest.mark.parametrize("as_string", [False, True])
def test_t_test_multi(names, as_string):
    res = _kidney_ols()
    if as_string:
        contrasts = "C(Weight)[T.2], C(Weight)[T.3], C(Weight)[T.3] - C(Weight)[T.2]"
    else:
        contrasts = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, -1, 1]])
    frame = smc.t_test_multi(res, contrasts, method="h", contrast_names=names)
    expected_index = ["c0", "c1", "c2"] if names is None else names
    assert frame.index.tolist() == expected_index
    expected_cols = ["coef", "std err", "t", "P>|t|", "Conf. Int. Low"]
    expected_cols += ["Conf. Int. Upp.", "pvalue-h", "reject-h"]
    assert frame.columns.tolist() == expected_cols
    for col in expected_cols[:-1]:
        expected = PAIRWISE_WEIGHT_R[col]
        assert_allclose(frame[col], expected, rtol=_rtol(col), err_msg=col)
    assert frame["reject-h"].all()

    # several methods add one pair of columns each, in order
    frame2 = smc.t_test_multi(res, contrasts, method=["hs", "fdr_bh"], alpha=0.01)
    assert frame2.columns.tolist()[6:] == [
        "pvalue-hs",
        "reject-hs",
        "pvalue-fdr_bh",
        "reject-fdr_bh",
    ]
    for method in ["hs", "fdr_bh"]:
        pvalues = frame2[f"pvalue-{method}"]
        assert_allclose(pvalues, PAIRWISE_WEIGHT_R[f"pvalue-{method}"], rtol=1e-10)
        assert_equal(frame2[f"reject-{method}"].values, pvalues <= 0.01)


def test_contrast_results_summary_frame_normal():
    # use_t=False gives z statistics and normal p-values and intervals
    from scipy import stats

    import statsmodels.api as sm

    rng = np.random.default_rng(20261127)
    exog = sm.add_constant(rng.standard_normal((50, 2)))
    endog = exog @ [1.0, 0.5, 0.0] + rng.standard_normal(50)
    res = sm.OLS(endog, exog).fit(use_t=False)
    r_matrix = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, -1.0]])
    tt = res.t_test(r_matrix)
    effect = r_matrix @ res.params
    sd = np.sqrt(np.diag(r_matrix @ res.cov_params() @ r_matrix.T))
    frame = tt.summary_frame(xname=["b1", "b1-b2"], alpha=0.1)
    assert frame.index.tolist() == ["b1", "b1-b2"]
    assert frame.columns.tolist()[2:4] == ["z", "P>|z|"]
    assert_allclose(frame["coef"], effect, rtol=1e-12)
    assert_allclose(frame["std err"], sd, rtol=1e-12)
    assert_allclose(frame["z"], effect / sd, rtol=1e-12)
    assert_allclose(frame["P>|z|"], 2 * stats.norm.sf(np.abs(effect / sd)), rtol=1e-10)
    q = stats.norm.ppf(0.95)
    assert_allclose(frame["Conf. Int. Low"], effect - q * sd, rtol=1e-12)
    assert_allclose(frame["Conf. Int. Upp."], effect + q * sd, rtol=1e-12)
    # default names
    assert tt.summary_frame().index.tolist() == ["c0", "c1"]

    ft = res.f_test(r_matrix)
    with pytest.raises(NotImplementedError, match="only available for t and z"):
        ft.summary_frame()


def test_contrast_results_str_repr():
    import statsmodels.api as sm

    rs = numpy.random.RandomState(918273)
    n = 60
    exog = sm.add_constant(rs.standard_normal((n, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rs.standard_normal(n)
    res = sm.OLS(endog, exog).fit()

    tt = res.t_test(np.eye(3))
    text = str(tt)
    assert repr(tt) == str(type(tt)) + "\n" + text
    for val in tt.effect:
        assert f"{val:0.4f}"[:6] in text

    ft = res.f_test(np.eye(3)[1:])
    text_f = str(ft)
    assert repr(ft) == str(type(ft)) + "\n" + text_f
    assert "F test" in text_f


def test_contrast_results_summary_title_xname():
    import statsmodels.api as sm

    rng = np.random.default_rng(918275)
    exog = sm.add_constant(rng.standard_normal((40, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(40)
    tt = sm.OLS(endog, exog).fit().t_test(np.eye(3))

    default = str(tt.summary())
    assert "Test for Constraints" in default
    for name in tt.c_names:
        assert name in default
    # an empty title removes the title line, the table is unchanged
    untitled = str(tt.summary(title=""))
    assert "Test for Constraints" not in untitled
    assert untitled == default[default.index("=") :]
    custom = str(tt.summary(xname=["const", "x1", "x2"], title="My constraints"))
    assert "My constraints" in custom
    assert "Test for Constraints" not in custom
    for name in ["const", "x1", "x2"]:
        assert name in custom
    # the confidence level follows alpha
    assert "[0.05" in str(tt.summary(alpha=0.1))

    with pytest.raises(ValueError, match="alpha must be in the range"):
        tt.conf_int(alpha=1.5)


def test_contrast_results_chi2_and_generic():
    from scipy import stats

    import statsmodels.api as sm

    rng = np.random.default_rng(918276)
    exog = sm.add_constant(rng.standard_normal((40, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(40)
    res = sm.OLS(endog, exog).fit()
    r_matrix = np.eye(3)[1:]

    # wald test with the chi2 distribution
    wt = res.wald_test(r_matrix, use_f=False, scalar=True)
    diff = r_matrix @ res.params
    stat = diff @ np.linalg.solve(r_matrix @ res.cov_params() @ r_matrix.T, diff)
    assert_allclose(wt.statistic, stat, rtol=1e-10)
    assert_allclose(wt.pvalue, stats.chi2.sf(stat, 2), rtol=1e-10)
    assert wt.distribution == "chi2"
    text = str(wt)
    assert text.startswith("<Wald test (chi2): statistic=")
    assert f"p-value={wt.pvalue}" in text
    assert "df_denom=2" in text

    # a normal test without an effect has no params table
    z = np.array([1.5, np.nan, -2.5])
    cr = smc.ContrastResults(statistic=z, distribution="norm")
    assert_allclose(cr.pvalue, 2 * stats.norm.sf(np.abs(z)), rtol=1e-12)
    assert np.isnan(cr.pvalue[1])
    assert cr.c_names is None
    assert str(cr).startswith("<Wald test: statistic=")
    with pytest.raises(NotImplementedError, match="not available"):
        cr.conf_int()

    # without any statistic, the p-value is not defined
    empty = smc.ContrastResults()
    assert np.isnan(empty.pvalue)
    assert empty.c_names is None


def test_wald_test_results_summary_frame_str_repr():
    import statsmodels.api as sm

    rs = numpy.random.RandomState(918274)
    n = 80
    exog = sm.add_constant(rs.standard_normal((n, 4)))
    endog = exog @ [1.0, 0.5, -0.5, 0.2, 0.1] + rs.standard_normal(n)
    res = sm.OLS(endog, exog).fit()

    wa = res.wald_test_terms(skip_single=False, scalar=True)
    assert isinstance(wa, smc.WaldTestResults)

    frame = wa.summary_frame()
    assert wa.dframe is frame
    assert wa.summary_frame() is frame  # cached, not recomputed

    text = str(wa)
    assert text == frame.to_string()
    assert repr(wa) == str(type(wa)) + "\n" + text
    for col in wa.col_names:
        assert col in frame.columns


def test_wald_test_results_direct_construction():
    import pytest
    from scipy import stats as sp_stats

    stat_chi2 = np.array([3.5, 8.2, 1.1])
    wa_chi2 = smc.WaldTestResults(stat_chi2, "chi2", dist_args=(4,))
    assert_almost_equal(wa_chi2.df_constraints, 4)
    assert_almost_equal(wa_chi2.pvalues, sp_stats.chi2.sf(stat_chi2, 4))

    stat_f = np.array([2.1, 5.4])
    wa_f = smc.WaldTestResults(stat_f, "F", dist_args=(3, 40))
    assert_almost_equal(wa_f.df_constraints, 3)
    assert_almost_equal(wa_f.df_denom, 40)
    assert_almost_equal(wa_f.pvalues, sp_stats.f.sf(stat_f, 3, 40))

    with pytest.raises(ValueError, match="only F and chi2"):
        smc.WaldTestResults(stat_chi2, "t", dist_args=(4,))


def test_wald_test_results_pvalues_and_col_names():
    # p-values that are given are used as they are
    stat = np.array([3.5, 8.2])
    pvalues = np.array([0.25, 0.01])
    wa = smc.WaldTestResults(stat, "chi2", dist_args=(4,), pvalues=pvalues)
    assert wa.pvalues is pvalues
    assert wa.col_names == ["chi2", "P>chi2", "df constraint"]
    wa_f = smc.WaldTestResults(stat, "F", dist_args=(4, 30))
    assert wa_f.col_names == ["F", "P>F", "df constraint", "df denom"]


def test_wald_test_results_chi2_table():
    # wald_test_terms of results with normal inference gives chi2 tests
    from scipy import stats

    import statsmodels.api as sm

    rng = np.random.default_rng(918277)
    exog = sm.add_constant(rng.standard_normal((80, 3)))
    endog = exog @ [1.0, 0.5, -0.5, 0.0] + rng.standard_normal(80)
    res = sm.OLS(endog, exog).fit(use_t=False)
    wa = res.wald_test_terms(skip_single=False, scalar=True)
    assert wa.distribution == "chi2"
    assert not hasattr(wa, "df_denom")
    for i in range(4):
        r_matrix = np.eye(4)[[i]]
        wt = res.wald_test(r_matrix, use_f=False, scalar=True)
        assert_allclose(wa.statistic[i], wt.statistic, rtol=1e-10)
        assert_allclose(wa.pvalues[i], stats.chi2.sf(wt.statistic, 1), rtol=1e-10)
    assert_equal(wa.df_constraints, [1, 1, 1, 1])
    assert wa.summary_frame().columns.tolist() == ["chi2", "P>chi2", "df constraint"]


class TestWaldTestNoncent:
    @classmethod
    def setup_class(cls):
        import statsmodels.api as sm

        rng = np.random.default_rng(20261129)
        exog = sm.add_constant(rng.standard_normal((60, 3)))
        endog = exog @ [1.0, 0.4, -0.3, 0.0] + rng.standard_normal(60)
        cls.res = sm.OLS(endog, exog).fit()
        cls.r_matrix = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]])
        cls.value = np.array([0.1, -0.2])
        cls.cov_c = cls.r_matrix @ cls.res.cov_params() @ cls.r_matrix.T

    def test_joint(self):
        res, r, v = self.res, self.r_matrix, self.value
        nc = smc.wald_test_noncent(res.params, r, v, res)
        # the noncentrality of the joint test is the wald statistic
        wt = res.wald_test((r, v), use_f=False, scalar=True)
        assert_allclose(nc, wt.statistic, rtol=1e-10)
        nc_g = smc.wald_test_noncent_generic(res.params, r, v, res.cov_params())
        assert_allclose(nc_g, wt.statistic, rtol=1e-10)

    def test_not_joint(self):
        res, r, v = self.res, self.r_matrix, self.value
        # one noncentrality per row, the t statistics of the t_test
        nc = smc.wald_test_noncent(res.params, r, v, res, joint=False)
        assert_allclose(nc, res.t_test((r, v)).tvalue.ravel(), rtol=1e-10)
        nc_g = smc.wald_test_noncent_generic(
            res.params, r, v, res.cov_params(), joint=False
        )
        assert_allclose(nc_g, nc, rtol=1e-12)

    def test_diff(self):
        # a given diff replaces r_matrix @ params - value
        res, r = self.res, self.r_matrix
        diff = np.array([0.5, 0.25])
        expected = diff @ np.linalg.solve(self.cov_c, diff)
        nc = smc.wald_test_noncent(res.params, r, None, res, diff=diff)
        assert_allclose(nc, expected, rtol=1e-12)
        nc_g = smc.wald_test_noncent_generic(
            res.params, r, None, res.cov_params(), diff=diff
        )
        assert_allclose(nc_g, expected, rtol=1e-12)
        nc_g = smc.wald_test_noncent_generic(
            res.params, r, None, res.cov_params(), diff=diff, joint=False
        )
        assert_allclose(nc_g, diff / np.sqrt(np.diag(self.cov_c)), rtol=1e-12)

    def test_value_none_generic(self):
        # value None is the same as a value of zero
        res, r = self.res, self.r_matrix
        nc = smc.wald_test_noncent_generic(res.params, r, None, res.cov_params())
        diff = r @ res.params
        assert_allclose(nc, diff @ np.linalg.solve(self.cov_c, diff), rtol=1e-12)


@pytest.mark.parametrize("rank_deficient", [False, True])
def test_contrastfromcols_1d_contrast_row(rank_deficient):
    # A 1-d L of length p != n is one row of a contrast matrix. The result is
    # the projection of L onto the row space of D, pinv(D) @ D @ L.
    rng = np.random.default_rng(20261126)
    x = rng.standard_normal((8, 2))
    if rank_deficient:
        # The third column repeats the second, so the row space of D is
        # spanned by e1 and (e2 + e3) / sqrt(2)
        D = np.column_stack([x, x[:, 1]])
        L = np.array([1.0, 1.0, 0.0])
        expected = [1.0, 0.5, 0.5]
    else:
        # Full column rank: every contrast is estimable and is returned as is
        D = np.column_stack([x, rng.standard_normal(8)])
        L = np.array([1.0, -2.0, 0.5])
        expected = L
    c = smc.contrastfromcols(L, D)
    assert_allclose(c, expected, rtol=1e-10)
    # The same as the row given as a (1, p) matrix
    assert_allclose(c, smc.contrastfromcols(L[None, :], D), rtol=1e-12)


def test_contrastfromcols_1d_square_design_is_column():
    # When n == p, a 1-d L is a column in the column space of D, and the
    # contrast is pinv(D) @ L, which is solve(D, L) for an invertible D
    rng = np.random.default_rng(20261127)
    D = rng.standard_normal((3, 3))
    L = rng.standard_normal(3)
    assert_allclose(smc.contrastfromcols(L, D), np.linalg.solve(D, L), rtol=1e-10)


def test_contrastfromcols_pseudo():
    # A given generalized inverse is used instead of pinv(D). The rows of
    # the design matrix, L.shape[1] == p, are their own contrasts
    from scipy import linalg

    rng = np.random.default_rng(20261130)
    D = rng.standard_normal((8, 3))
    L = np.array([[1.0, -1.0, 0.0], [0.0, 2.0, 1.0]])
    pseudo = linalg.pinv(D)
    # atol: the zero entries are zero only up to rounding
    contrast = smc.contrastfromcols(L, D, pseudo=pseudo)
    assert_allclose(contrast, L, rtol=1e-10, atol=1e-12)
    # columns in the column space of D, L.shape[0] == n
    contrast = smc.contrastfromcols(D @ L.T, D, pseudo=pseudo)
    assert_allclose(contrast, L, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "shape",
    [(), (4,), (5, 4), (8, 3, 2)],
    ids=["scalar", "1d-other-length", "2d-mismatch", "3d"],
)
def test_contrastfromcols_bad_shape(shape):
    rng = np.random.default_rng(20261128)
    D = rng.standard_normal((8, 3))
    with pytest.raises(ValueError, match="L must be 2-d"):
        smc.contrastfromcols(np.ones(shape), D)
