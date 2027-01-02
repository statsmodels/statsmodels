import pickle
import re
import warnings

import numpy as np
import numpy.random
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import stats

import statsmodels.api as sm
import statsmodels.formula
from statsmodels.formula._manager import HAVE_FORMULAIC, HAVE_PATSY
import statsmodels.stats.contrast as smc
from statsmodels.stats.contrast import Contrast
from statsmodels.tools.sm_exceptions import HypothesisTestWarning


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
        # noise is orthogonal to X, so only the column X[:, 2] is left. A
        # contrast is determined up to its scale.
        assert c.rank == 1
        matrix = c.contrast_matrix
        # atol: the other entries are zero up to rounding
        assert_allclose(matrix / matrix[2], np.eye(10)[2], rtol=0, atol=1e-12)

    def test_estimable(self):
        # The term is a column of X2, so it is estimable although X2 is not of
        # full rank. The minimum norm solution splits it between the two equal
        # columns.
        X2 = np.column_stack((self.X, self.X[:, 5]))
        c = Contrast(self.X[:, 5], X2)
        expected = np.zeros(11)
        expected[[5, 10]] = 0.5
        # atol: the other entries are zero up to rounding
        assert_allclose(c.contrast_matrix, expected, rtol=0, atol=1e-12)
        assert c.rank == 1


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
    # ignore has no effect and is deprecated, a main effect is unaffected;
    # passing it warns whatever its value, so that no call breaks silently
    # when it is removed
    for ignore in [True, False]:
        with pytest.warns(FutureWarning, match="ignore has no effect"):
            pw = smc.t_test_pairwise(res, "C(Weight)", ignore=ignore)
        assert_equal(pw.result_frame.values, expected.values)
    assert_allclose(expected["pvalue-hs"], PAIRWISE_WEIGHT_R["pvalue-hs"], rtol=1e-10)
    with pytest.raises(TypeError, match="ignore must be a bool"):
        smc.t_test_pairwise(res, "C(Weight)", ignore=np.array([True, False]))

    with pytest.raises(ValueError, match="factor_labels has the wrong length"):
        smc.t_test_pairwise(res, "C(Weight)", factor_labels=["A", "B"])
    # a name that is not a term, for example the column name instead of the
    # term name, gives the names of the terms
    for term_name in ["Weight", "C(Weight, Sum)"]:
        with pytest.raises(ValueError, match=r"is not a term of the model.*C\(Weight\)"):
            smc.t_test_pairwise(res, term_name)
        with pytest.raises(ValueError, match="is not a term of the model"):
            res.t_test_pairwise(term_name)


ENGINES = (["patsy"] if HAVE_PATSY else []) + (["formulaic"] if HAVE_FORMULAIC else [])


@pytest.fixture(params=ENGINES)
def engine(request, monkeypatch):
    monkeypatch.setattr(statsmodels.formula.options, "formula_engine", request.param)
    return request.param


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("ignore", [None, False, True])
@pytest.mark.parametrize(
    "formula",
    [
        "C(Duration) * C(Weight)",
        "C(Duration) + C(Duration):C(Weight)",
        "C(Duration):C(Weight)",
    ],
)
def test_t_test_pairwise_interaction_raises(engine, formula, ignore):
    # The comparisons of an interaction term used only the coding of its
    # first factor, applied to the first columns of the interaction, so they
    # were wrong. They raise whatever ignore is.
    from statsmodels.formula.api import ols
    from statsmodels.stats.tests.test_anova import kidney_table

    res = ols(f"np.log(Days+1) ~ {formula}", kidney_table.drop([0, 1, 2])).fit()
    term = "C(Duration):C(Weight)"
    match = r"interaction effects are not supported: 'C\(Duration\):C\(Weight\)'"
    if ignore is not None:
        with pytest.warns(FutureWarning, match="ignore has no effect"):
            with pytest.raises(ValueError, match=match):
                smc.t_test_pairwise(res, term, ignore=ignore)
    else:
        with pytest.raises(ValueError, match=match):
            smc.t_test_pairwise(res, term)
        with pytest.raises(ValueError, match=match):
            res.t_test_pairwise(term)


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("other", ["C(Duration)", "Duration"])
def test_t_test_pairwise_main_effect_in_interaction(engine, other):
    # With treatment coding, the C(Weight) coefficients of a model with an
    # interaction are the differences between the Weight levels at the
    # reference level of the other factor (Duration 1), or at zero of a
    # numeric variable (Duration 0). This is said in a warning.
    from statsmodels.formula.api import ols
    from statsmodels.stats.tests.test_anova import kidney_table

    data = kidney_table.drop([0, 1, 2])
    res = ols(f"np.log(Days+1) ~ C(Weight) * {other}", data).fit()
    message = f"'C(Weight)' also appears in the interaction term(s) C(Weight):{other}."
    match = re.escape(message)
    with pytest.warns(HypothesisTestWarning, match=match):
        pw = smc.t_test_pairwise(res, "C(Weight)")
    with pytest.warns(HypothesisTestWarning, match="the reference levels"):
        pw_method = res.t_test_pairwise("C(Weight)")
    assert_equal(pw_method.result_frame.values, pw.result_frame.values)

    # Both models fit each Weight level separately: the cell means of the
    # Duration levels 1 and 2, or the line through them in Duration
    y = np.log(data["Days"] + 1)
    mean_1 = y[data["Duration"] == 1].groupby(data["Weight"]).mean()
    mean_2 = y[data["Duration"] == 2].groupby(data["Weight"]).mean()
    level = mean_1 if other == "C(Duration)" else 2 * mean_1 - mean_2
    expected = [level[2] - level[1], level[3] - level[1], level[3] - level[2]]
    assert_allclose(pw.result_frame["coef"], expected, rtol=1e-10)


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
def test_t_test_pairwise_other_interaction_no_warning(engine):
    # An interaction of other variables does not change the C(Weight)
    # comparisons, which are the differences of its coefficients
    from statsmodels.formula.api import ols
    from statsmodels.stats.tests.test_anova import kidney_table

    data = kidney_table.drop([0, 1, 2])
    res = ols("np.log(Days+1) ~ C(Weight) + C(Duration) * ID", data).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error", HypothesisTestWarning)
        pw = smc.t_test_pairwise(res, "C(Weight)")
    b2, b3 = res.params["C(Weight)[T.2]"], res.params["C(Weight)[T.3]"]
    assert_allclose(pw.result_frame["coef"], [b2, b3, b3 - b2], rtol=1e-10)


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


@pytest.mark.parametrize(
    "statistic",
    [1.5, -2.5, 2, np.float64(1.5), [1.5, -2.5], (2, -3), np.array([1.5, -2.5])],
    ids=["float", "negative", "int", "numpy-float", "list", "int-tuple", "array"],
)
def test_contrast_results_normal_statistic_types(statistic):
    # a float, an int and a sequence of the normal statistic work as an array
    from scipy import stats

    cr = smc.ContrastResults(statistic=statistic, distribution="norm")
    expected = 2 * stats.norm.sf(np.abs(np.asarray(statistic, dtype=float)))
    assert_allclose(cr.pvalue, expected, rtol=1e-12)
    assert np.shape(cr.pvalue) == np.shape(statistic)
    assert cr.statistic is statistic
    assert str(cr) == f"<Wald test: statistic={statistic}, p-value={cr.pvalue}>"

    cr = smc.ContrastResults(statistic=np.nan, distribution="norm")
    assert np.isnan(cr.pvalue)


@pytest.mark.parametrize("use_t", [True, False])
@pytest.mark.parametrize("k_constraints", [1, 2])
def test_t_test_shapes(k_constraints, use_t):
    # one restriction gives 1-d arrays, as several restrictions do
    rng = np.random.default_rng(12345)
    exog = sm.add_constant(rng.standard_normal((50, 2)))
    res = sm.OLS(exog.sum(1) + rng.standard_normal(50), exog).fit()

    tt = res.t_test(np.eye(3)[:k_constraints], use_t=use_t, future_shape=True)
    for name in ("effect", "sd", "tvalue", "statistic", "pvalue"):
        assert np.shape(getattr(tt, name)) == (k_constraints,), name
    assert tt.conf_int().shape == (k_constraints, 2)
    assert_allclose(tt.sd, res.bse[:k_constraints], rtol=1e-12)
    assert_allclose(tt.tvalue, res.tvalues[:k_constraints], rtol=1e-12)
    dist = stats.t(res.df_resid) if use_t else stats.norm
    assert_allclose(tt.pvalue, 2 * dist.sf(np.abs(tt.tvalue)), rtol=1e-12)
    table = tt.summary_frame()
    assert table.shape == (k_constraints, 6)
    assert_allclose(table["std err"], tt.sd, rtol=1e-12)


def _one_restriction_results():
    rng = np.random.default_rng(12345)
    exog = sm.add_constant(rng.standard_normal((50, 2)))
    return sm.OLS(exog.sum(1) + rng.standard_normal(50), exog).fit()


def _no_warning(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return func(*args, **kwargs)


def _assert_shapes(results, names, future_shape):
    # future_shape: 1-d arrays. Otherwise (1, 1) and a 0-d p-value, as in 0.15
    for name in names:
        value = getattr(results, name)
        assert type(value) is np.ndarray, name
        if future_shape:
            assert value.shape == (1,), name
        elif name == "pvalue":
            assert value.shape == ()
        else:
            assert value.shape == (1, 1), name


@pytest.mark.parametrize("r_matrix", [[0, 1, 0], "x1 = 0"], ids=["array", "str"])
@pytest.mark.parametrize("use_t", [True, False])
def test_t_test_one_restriction_default_warns(use_t, r_matrix):
    res = _one_restriction_results()
    msg = "t_test with a single restriction are deprecated.*Pass future_shape=True"
    with pytest.warns(FutureWarning, match=msg) as record:
        tt = res.t_test(r_matrix, use_t=use_t)
    assert len(record) == 1
    assert record[0].filename == __file__

    names = ("sd", "tvalue", "statistic", "pvalue")
    _assert_shapes(tt, names, future_shape=False)
    assert tt.effect.shape == (1,)
    assert_allclose(tt.sd[0][0], res.bse[1], rtol=1e-12)
    assert_allclose(tt.tvalue[0][0], res.tvalues[1], rtol=1e-12)
    assert_allclose(tt.statistic[0, 0], res.tvalues[1], rtol=1e-12)
    dist = stats.t(res.df_resid) if use_t else stats.norm
    pvalue = 2 * dist.sf(np.abs(res.tvalues[1]))
    assert_allclose(_no_warning(float, tt.pvalue), pvalue, rtol=1e-12)
    assert _no_warning(format, tt.pvalue, ".3f") == f"{pvalue:.3f}"


@pytest.mark.parametrize("use_t", [True, False])
def test_t_test_flat_one_restriction(use_t):
    res = _one_restriction_results()
    r_matrix = [0, 1, 0]
    with pytest.warns(FutureWarning, match="Pass future_shape=True"):
        default = res.t_test(r_matrix, use_t=use_t)
    old = _no_warning(res.t_test, r_matrix, use_t=use_t, future_shape=False)
    new = _no_warning(res.t_test, r_matrix, use_t=use_t, future_shape=True)
    names = ("sd", "tvalue", "statistic", "pvalue")
    _assert_shapes(old, names, future_shape=False)
    _assert_shapes(new, names, future_shape=True)
    for name in ("effect",) + names:
        value = getattr(new, name)
        assert_allclose(np.squeeze(getattr(old, name)), value[0], rtol=1e-12)
        assert_allclose(getattr(default, name), getattr(old, name), rtol=1e-12)

    # the same tables for both shapes
    assert old.conf_int().shape == new.conf_int().shape == (1, 2)
    assert_allclose(old.conf_int(), new.conf_int(), rtol=1e-12)
    frame = _no_warning(new.summary_frame)
    assert frame.shape == (1, 6)
    assert_allclose(_no_warning(old.summary_frame), frame, rtol=1e-12)
    assert str(_no_warning(old.summary)) == str(_no_warning(new.summary))

    for tt in (old, new):
        loaded = pickle.loads(pickle.dumps(tt))
        for name in names:
            value = getattr(loaded, name)
            assert type(value) is np.ndarray
            assert value.shape == getattr(tt, name).shape


@pytest.mark.parametrize("future_shape", [None, True, False])
@pytest.mark.parametrize("use_t", [True, False])
def test_t_test_several_restrictions_unchanged(use_t, future_shape):
    res = _one_restriction_results()
    tt = _no_warning(res.t_test, np.eye(3)[:2], use_t=use_t, future_shape=future_shape)
    for name in ("effect", "sd", "tvalue", "statistic", "pvalue"):
        value = getattr(tt, name)
        assert type(value) is np.ndarray
        assert value.shape == (2,), name
    assert_allclose(tt.sd, res.bse[:2], rtol=1e-12)


@pytest.mark.parametrize("use_f", [True, False])
@pytest.mark.parametrize("k_constraints", [1, 2])
def test_wald_test_array_flat(use_f, k_constraints):
    # a Wald test has one statistic also with several restrictions. In 0.15
    # it had shape (1, 1) with scalar=False and the p-value was a 0-d array
    res = _one_restriction_results()
    r_matrix = np.eye(3)[:k_constraints]
    ref = _no_warning(res.wald_test, r_matrix, use_f=use_f)
    msg = "wald_test with scalar=False are deprecated.*Pass future_shape=True"
    with pytest.warns(FutureWarning, match=msg) as record:
        default = res.wald_test(r_matrix, use_f=use_f, scalar=False)
    assert len(record) == 1
    assert record[0].filename == __file__
    old = _no_warning(
        res.wald_test, r_matrix, use_f=use_f, scalar=False, future_shape=False
    )
    new = _no_warning(
        res.wald_test, r_matrix, use_f=use_f, scalar=False, future_shape=True
    )

    names = ["statistic", "pvalue", "fvalue" if use_f else "tvalue"]
    for wt, future_shape in [(default, False), (old, False), (new, True)]:
        _assert_shapes(wt, names, future_shape)
        assert_allclose(np.squeeze(wt.statistic), ref.statistic, rtol=1e-12)
        assert_allclose(np.squeeze(wt.pvalue), ref.pvalue, rtol=1e-12)
    assert _no_warning(float, default.pvalue) == float(np.squeeze(old.pvalue))
    assert str(pickle.loads(pickle.dumps(old))) == str(old)


@pytest.mark.parametrize("future_shape", [None, True, False])
def test_wald_test_scalar_ignores_future_shape(future_shape):
    res = _one_restriction_results()
    wt = _no_warning(res.wald_test, [0, 1, 0], future_shape=future_shape)
    assert type(wt.statistic) is float
    assert type(wt.pvalue) is float
    ft = _no_warning(res.f_test, [0, 1, 0])
    assert type(ft.statistic) is float


@pytest.mark.parametrize("method", ["t_test", "wald_test"])
def test_flat_invalid(method):
    res = _one_restriction_results()
    with pytest.raises(TypeError, match="future_shape must be"):
        getattr(res, method)([0, 1, 0], future_shape="yes")


def test_contrast_conf_int_alpha_array_one_restriction():
    # 0.15 returned the lower limits of all levels, then the upper limits
    res = _one_restriction_results()
    alpha = np.array([0.05, 0.1, 0.2])
    new = res.t_test([0, 1, 0], future_shape=True)
    old = res.t_test([0, 1, 0], future_shape=False)
    expected = np.vstack([new.conf_int(alpha=a) for a in alpha])
    with pytest.warns(FutureWarning, match="will raise a TypeError"):
        assert_allclose(new.conf_int(alpha=alpha), expected, rtol=1e-12)
    with pytest.warns(FutureWarning, match="will raise a TypeError"):
        assert_allclose(
            old.conf_int(alpha=alpha), expected.T.reshape(1, 6), rtol=1e-12
        )


def test_internal_callers_do_not_warn():
    # a factor with two levels has one pairwise restriction
    rng = np.random.default_rng(12345)
    data = pd.DataFrame({"y": rng.standard_normal(20), "g": ["a", "b"] * 10})
    res = sm.formula.ols("y ~ C(g)", data).fit()
    pairwise = _no_warning(res.t_test_pairwise, "C(g)")
    assert_allclose(pairwise.result_frame["pvalue-hs"], res.pvalues.iloc[1:])

    # wald_test_terms keeps the shapes of 0.15 with scalar=False, with one
    # warning of its own and none from its calls of wald_test
    msg = "wald_test_terms with scalar=False are deprecated"
    with pytest.warns(FutureWarning, match=msg) as record:
        table = res.wald_test_terms(scalar=False).table
    assert len(record) == 1
    assert record[0].filename == __file__
    for statistic, pvalue in zip(table["statistic"], table["pvalue"], strict=True):
        assert statistic.shape == (1, 1)
        assert pvalue.shape == ()


@pytest.mark.parametrize("future_shape", [True, False])
def test_wald_test_terms_future_shape(future_shape):
    rng = np.random.default_rng(12345)
    data = pd.DataFrame(
        {
            "y": rng.standard_normal(30),
            "x": rng.standard_normal(30),
            "g": ["a", "b", "c"] * 10,
        }
    )
    res = sm.formula.ols("y ~ x + C(g)", data).fit()
    expected = res.wald_test_terms().table
    wtt = _no_warning(res.wald_test_terms, scalar=False, future_shape=future_shape)
    shapes = ((1,), (1,)) if future_shape else ((1, 1), ())
    for name, shape in zip(["statistic", "pvalue"], shapes, strict=True):
        for value, scalar in zip(wtt.table[name], expected[name], strict=True):
            assert value.shape == shape
            assert_allclose(np.ravel(value), [scalar], rtol=1e-12)
    # no effect and no warning with the scalars of the default
    table = _no_warning(res.wald_test_terms, future_shape=future_shape).table
    pd.testing.assert_frame_equal(table, expected)
    with pytest.raises(TypeError, match="future_shape must be"):
        res.wald_test_terms(scalar=False, future_shape=1)


@pytest.mark.parametrize("use_f", [True, False])
@pytest.mark.parametrize("k_constraints", [1, 2])
def test_wald_test_shapes(k_constraints, use_f):
    # the statistic and the p-value are floats, or (1,) with scalar=False
    rng = np.random.default_rng(12345)
    exog = sm.add_constant(rng.standard_normal((50, 2)))
    res = sm.OLS(exog.sum(1) + rng.standard_normal(50), exog).fit()
    r_matrix = np.eye(3)[:k_constraints]

    wt = res.wald_test(r_matrix, use_f=use_f)
    assert type(wt.statistic) is float
    assert type(wt.pvalue) is float
    wt_arr = res.wald_test(r_matrix, use_f=use_f, scalar=False, future_shape=True)
    assert wt_arr.statistic.shape == (1,)
    assert wt_arr.pvalue.shape == (1,)
    assert_allclose(wt_arr.statistic, wt.statistic, rtol=1e-12)
    assert_allclose(wt_arr.pvalue, wt.pvalue, rtol=1e-12)


@pytest.mark.parametrize("scalar", [True, False])
@pytest.mark.parametrize("k_constraints", [1, 2])
def test_f_test_infinite_df(k_constraints, scalar):
    # the p-value was nan, the limit of the F test is the chi2 test
    rng = np.random.default_rng(12345)
    endog = rng.standard_normal(100).cumsum()
    res = sm.tsa.SARIMAX(endog, order=(2, 0, 0)).fit(disp=False)
    assert np.isinf(res.df_resid)
    r_matrix = np.eye(3)[:k_constraints]

    kwds = {"scalar": scalar, "future_shape": True}
    ft = res.wald_test(r_matrix, use_f=True, **kwds)
    wt = res.wald_test(r_matrix, use_f=False, **kwds)
    assert ft.distribution == "F"
    assert np.shape(ft.pvalue) == np.shape(wt.pvalue)
    assert_allclose(ft.statistic * k_constraints, wt.statistic, rtol=1e-12)
    assert_allclose(ft.pvalue, wt.pvalue, rtol=1e-12)
    assert_allclose(res.f_test(r_matrix).pvalue, wt.pvalue, rtol=1e-12)


@pytest.mark.parametrize("df_num", [1, 3])
def test_contrast_results_f_limit(df_num):
    # the p-value is continuous in df_denom
    limit = smc.ContrastResults(F=2.5, df_num=df_num, df_denom=np.inf)
    large = smc.ContrastResults(F=2.5, df_num=df_num, df_denom=1e8)
    assert type(limit.pvalue) is float
    assert_allclose(limit.pvalue, large.pvalue, rtol=1e-6)


def test_contrast_results_empty_str_repr():
    empty = smc.ContrastResults()
    assert empty.distribution is None
    assert empty.statistic is None
    text = "<Wald test: statistic=None, p-value=nan>"
    assert str(empty) == text
    assert repr(empty) == str(type(empty)) + "\n" + text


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


@pytest.mark.parametrize("joint", [True, False])
def test_wald_test_noncent_value_none(joint):
    # value None is documented as a value of zero, but raised a TypeError
    import statsmodels.api as sm

    rs = numpy.random.RandomState(918278)
    exog = sm.add_constant(rs.standard_normal((50, 2)))
    endog = exog @ [1.0, 0.3, -0.2] + rs.standard_normal(50)
    res = sm.OLS(endog, exog).fit()
    r_matrix = np.eye(3)[1:]
    nc = smc.wald_test_noncent(res.params, r_matrix, None, res, joint=joint)
    nc_zero = smc.wald_test_noncent(res.params, r_matrix, np.zeros(2), res, joint=joint)
    assert_allclose(nc, nc_zero, rtol=1e-13)
    if joint:
        expected = res.wald_test(r_matrix, use_f=False, scalar=True).statistic
    else:
        expected = res.tvalues[1:]
    assert_allclose(nc, expected, rtol=1e-10)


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


def test_wald_test_results_without_table():
    # the summary frame and the printed table are built from the attributes
    from scipy import stats

    stat = np.array([3.5, 8.2, 1.1])
    wa = smc.WaldTestResults(stat, "chi2", dist_args=(4,))
    frame = wa.summary_frame()
    assert frame.columns.tolist() == ["chi2", "P>chi2", "df constraint"]
    assert_equal(frame["chi2"].values, stat)
    assert_allclose(frame["P>chi2"], stats.chi2.sf(stat, 4), rtol=1e-12)
    assert_equal(frame["df constraint"].values, [4, 4, 4])
    assert wa.summary_frame() is frame
    assert str(wa) == frame.to_string()
    assert repr(wa) == str(type(wa)) + "\n" + frame.to_string()

    wa_f = smc.WaldTestResults(2.1, "F", dist_args=(3, 40))
    frame_f = wa_f.summary_frame()
    assert frame_f.columns.tolist() == ["F", "P>F", "df constraint", "df denom"]
    assert_allclose(frame_f["F"], [2.1], rtol=1e-12)
    assert_allclose(frame_f["P>F"], [stats.f.sf(2.1, 3, 40)], rtol=1e-12)
    assert_equal(frame_f["df constraint"].values, [3])
    assert_equal(frame_f["df denom"].values, [40])
    assert str(wa_f) == frame_f.to_string()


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


@pytest.fixture(scope="module")
def t_test_res():
    rng = np.random.default_rng(918276)
    exog = sm.add_constant(rng.standard_normal((40, 2)))
    endog = exog @ [1.0, 0.5, 0.0] + rng.standard_normal(40)
    return sm.OLS(endog, exog).fit().t_test(np.eye(3))


def test_contrast_conf_int_alpha_array_warns(t_test_res):
    alpha = np.array([0.05, 0.1, 0.2])
    expected = [t_test_res.conf_int(alpha=a)[i] for i, a in enumerate(alpha)]
    with pytest.warns(FutureWarning, match="will raise a TypeError"):
        res = t_test_res.conf_int(alpha=alpha)
    assert_allclose(res, expected)


@pytest.mark.parametrize("alpha", [[0.05, 1.5, 0.1], [0.05, 0.0, 0.1]])
def test_contrast_conf_int_alpha_array_invalid(t_test_res, alpha):
    with pytest.raises(TypeError, match="alpha must be float_like"):
        t_test_res.conf_int(alpha=np.array(alpha))


def test_contrast_summary_frame_alpha_array_warns(t_test_res):
    alpha = np.array([0.05, 0.1, 0.2])
    frames = [t_test_res.summary_frame(alpha=a) for a in alpha]
    expected = pd.concat([f.iloc[[i]] for i, f in enumerate(frames)])
    for container in (np.asarray, pd.Series):
        with pytest.warns(FutureWarning, match="will raise a TypeError") as record:
            res = t_test_res.summary_frame(alpha=container(alpha))
        assert record[0].filename == __file__
        pd.testing.assert_frame_equal(res, expected, rtol=1e-13)


@pytest.mark.parametrize(
    "method, r_matrix",
    [
        ("summary", np.eye(3)),
        ("summary", np.eye(3)[:1]),
        ("summary_frame", np.eye(3)[:1]),
    ],
)
def test_contrast_summary_alpha_array_raises(t_test_res, method, r_matrix):
    # the table has one pair of limits for each constraint
    res = smc.ContrastResults(
        effect=t_test_res.effect[: len(r_matrix)],
        sd=t_test_res.sd[: len(r_matrix)],
        t=t_test_res.statistic[: len(r_matrix)],
        df_denom=t_test_res.df_denom,
    )
    with pytest.raises(TypeError, match="alpha must be float_like"):
        getattr(res, method)(alpha=np.array([0.05, 0.1, 0.2]))


@pytest.mark.parametrize(
    "effect, sd, df_denom",
    [
        # no residual degrees of freedom, the limits would be nan
        (np.ones(3), np.ones(3), 0),
        (np.ones(3), np.array([1.0, np.nan, 1.0]), 10),
        # a column of effects does not give one interval per row
        (np.ones((3, 1)), np.ones((3, 1)), 10),
        (np.ones(2), np.ones(2), 10),
    ],
)
def test_contrast_conf_int_alpha_array_no_intervals(effect, sd, df_denom):
    res = smc.ContrastResults(effect=effect, sd=sd, t=effect, df_denom=df_denom)
    with pytest.raises(TypeError, match="alpha must be float_like"):
        res.conf_int(alpha=np.array([0.05, 0.1, 0.2]))
