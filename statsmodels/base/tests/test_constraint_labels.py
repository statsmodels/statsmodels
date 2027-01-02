"""
Labelled constraint matrices and constraint values

The columns of a DataFrame constraint matrix are matched to the parameter
names, and the index of pandas constraint values to the index of the
constraint matrix, see the labelled-input rule in ``match_by_labels``. With
the option ``future.match_labels`` off, they are used by position, with a
``LabelMatchingWarning`` where matching changes the result.
"""

from functools import partial
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels import option_context
import statsmodels.api as sm
from statsmodels.imputation import mice
from statsmodels.multivariate.multivariate_ols import _MultivariateOLS
from statsmodels.tools.sm_exceptions import LabelMatchingWarning

NOBS = 120
NAMES = ["const", "x1", "x2"]
REORDERED = ["x2", "const", "x1"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(20261221)
    exog = pd.DataFrame(
        {
            "const": 1.0,
            "x1": rng.standard_normal(NOBS),
            "x2": rng.standard_normal(NOBS),
        }
    )
    endog = exog.to_numpy() @ [1.0, 0.5, -0.3] + rng.standard_normal(NOBS)
    mu = np.exp(0.2 + 0.3 * exog["x1"] - 0.2 * exog["x2"])
    return {
        "exog": exog,
        "endog": pd.Series(endog, name="y"),
        "count": pd.Series(rng.poisson(mu), name="c"),
        "binary": pd.Series((endog > 1).astype(float), name="b"),
        "groups": np.repeat(np.arange(NOBS // 4), 4),
    }


# Restrictions with distinct values in each column, so that the order of the
# columns matters, labelled by their rows
R = pd.DataFrame([[0.0, 1.0, -1.0], [1.0, 0.5, 0.0]], index=["r1", "r2"], columns=NAMES)
Q = pd.Series([0.2, 1.0], index=["r1", "r2"])


def _contrast_value(res):
    # the statistic of a test result
    if hasattr(res, "fvalue") and res.fvalue is not None:
        return np.atleast_1d(np.squeeze(res.fvalue))
    if hasattr(res, "tvalue") and res.tvalue is not None:
        return np.atleast_1d(np.squeeze(res.tvalue))
    return np.atleast_1d(np.squeeze(res.statistic))


def _ols(data):
    return sm.OLS(data["endog"], data["exog"]).fit()


TESTS = {
    "t_test": lambda res, r: _contrast_value(res.t_test(r, future_shape=True)),
    "f_test": lambda res, r: _contrast_value(res.f_test(r)),
    "wald_test": lambda res, r: _contrast_value(res.wald_test(r, scalar=True)),
}


def _call_quietly(fn, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        return fn(*args)


def _expect_warning(fn, *args, match="another order"):
    with pytest.warns(LabelMatchingWarning, match=match) as rec:
        out = fn(*args)
    assert len(rec) == 1
    assert rec[0].filename == __file__
    return out, str(rec[0].message)


@pytest.mark.parametrize("method", list(TESTS))
@pytest.mark.parametrize("option", [False, True])
def test_results_tests_reordered_columns(data, method, option):
    res = _ols(data)
    test = TESTS[method]
    r_perm = R[REORDERED]
    positional = _call_quietly(test, res, r_perm.to_numpy())
    matched = _call_quietly(test, res, R.to_numpy())
    assert not np.allclose(positional, matched)
    with option_context("future.match_labels", option):
        if option:
            value = _call_quietly(test, res, r_perm)
            assert_allclose(value, matched, rtol=1e-12)
        else:
            value, msg = _expect_warning(test, res, r_perm)
            assert_allclose(value, positional, rtol=1e-12)
            assert f"OLSResults.{method} pairs labelled inputs" in msg
            assert "r_matrix.columns has the labels of the parameter names" in msg


@pytest.mark.parametrize("method", ["f_test", "wald_test", "t_test"])
@pytest.mark.parametrize("option", [False, True])
def test_results_tests_reordered_values(data, method, option):
    # q in another order than the rows of R; R is in the order of the params
    res = _ols(data)
    test = TESTS[method]
    q_perm = Q.iloc[::-1]
    positional = _call_quietly(test, res, (R.to_numpy(), q_perm.to_numpy()))
    matched = _call_quietly(test, res, (R.to_numpy(), Q.to_numpy()))
    assert not np.allclose(positional, matched)
    with option_context("future.match_labels", option):
        if option:
            value = _call_quietly(test, res, (R, q_perm))
            assert_allclose(value, matched, rtol=1e-12)
        else:
            value, msg = _expect_warning(test, res, (R, q_perm))
            assert_allclose(value, positional, rtol=1e-12)
            assert "q_matrix.index has the labels of r_matrix.index" in msg


@pytest.mark.parametrize("method", list(TESTS))
@pytest.mark.parametrize("option", [False, True])
def test_results_tests_different_labels(data, method, option):
    res = _ols(data)
    test = TESTS[method]
    other = R.set_axis(["const", "x1", "z"], axis=1)
    positional = _call_quietly(test, res, other.to_numpy())
    with option_context("future.match_labels", option):
        if option:
            with pytest.raises(ValueError, match="different labels"):
                test(res, other)
            with pytest.raises(ValueError, match="different labels"):
                test(res, (R, Q.set_axis(["r1", "r3"])))
        else:
            value, _ = _expect_warning(test, res, other, match="will raise")
            assert_allclose(value, positional, rtol=1e-12)


@pytest.mark.parametrize(
    "kind", ["same", "default", "array", "default-rows", "series", "strings"]
)
@pytest.mark.parametrize("method", list(TESTS))
@pytest.mark.parametrize("option", [False, True])
def test_results_tests_unchanged(data, method, option, kind):
    # inputs whose result does not depend on the option, without a warning
    res = _ols(data)
    test = TESTS[method]
    expected = _call_quietly(test, res, (R.to_numpy(), Q.to_numpy()))
    if kind == "same":
        r_matrix = (R, Q)
    elif kind == "default":
        r_matrix = (R.reset_index(drop=True).T.reset_index(drop=True).T, Q.to_numpy())
    elif kind == "array":
        r_matrix = (R.to_numpy(), Q.to_numpy())
    elif kind == "default-rows":
        # q labelled by labels other than 0, 1 next to rows without labels
        r_matrix = (R.reset_index(drop=True), Q)
    elif kind == "series":
        # one restriction as a Series in the order of the names
        r_matrix = (R.iloc[0], Q.iloc[:1].to_numpy())
        expected = _call_quietly(test, res, (R.to_numpy()[:1], Q.to_numpy()[:1]))
    else:
        r_matrix = "x1 - x2 = 0.2, const + 0.5 * x1 = 1"
    with option_context("future.match_labels", option):
        value = _call_quietly(test, res, r_matrix)
    assert_allclose(value, expected, rtol=1e-12)


@pytest.mark.parametrize("option", [False, True])
def test_shuffled_default_rows(data, option):
    # q labelled 1, 0 next to the rows 0, 1 of an array R is matched by label
    res = _ols(data)
    q_perm = pd.Series(Q.to_numpy()[::-1], index=[1, 0])
    positional = res.f_test((R.to_numpy(), q_perm.to_numpy())).fvalue
    matched = res.f_test((R.to_numpy(), Q.to_numpy())).fvalue
    with option_context("future.match_labels", option):
        if option:
            value = _call_quietly(res.f_test, (R.to_numpy(), q_perm)).fvalue
            assert_allclose(value, matched, rtol=1e-12)
        else:
            value, msg = _expect_warning(res.f_test, (R.to_numpy(), q_perm))
            assert_allclose(value.fvalue, positional, rtol=1e-12)
            assert "the rows of r_matrix" in msg


@pytest.mark.parametrize("option", [False, True])
def test_series_one_restriction(data, option):
    res = _ols(data)
    row = R.iloc[0]
    t_test = partial(res.t_test, future_shape=True)
    positional = t_test(row[REORDERED].to_numpy()).tvalue
    matched = t_test(row.to_numpy()).tvalue
    with option_context("future.match_labels", option):
        if option:
            value = _call_quietly(t_test, row[REORDERED]).tvalue
            assert_allclose(value, matched, rtol=1e-12)
        else:
            value, msg = _expect_warning(t_test, row[REORDERED])
            assert_allclose(value.tvalue, positional, rtol=1e-12)
            assert "r_matrix.index has the labels of the parameter names" in msg


@pytest.mark.parametrize("option", [False, True])
def test_cov_params(data, option):
    res = _ols(data)
    r_perm = R[REORDERED]
    other = R.iloc[::-1]
    other_perm = other[["x1", "x2", "const"]]
    positional = res.cov_params(r_matrix=r_perm.to_numpy(), other=other_perm.to_numpy())
    matched = res.cov_params(r_matrix=R.to_numpy(), other=other.to_numpy())
    assert not np.allclose(positional, matched)
    with option_context("future.match_labels", option):
        if option:
            value = res.cov_params(r_matrix=r_perm, other=other_perm)
            assert_allclose(value, matched, rtol=1e-12)
            with pytest.raises(ValueError, match="different labels"):
                res.cov_params(r_matrix=R.set_axis(["a", "b", "c"], axis=1))
        else:
            with pytest.warns(LabelMatchingWarning) as rec:
                value = res.cov_params(r_matrix=r_perm, other=other_perm)
            assert len(rec) == 2
            assert all(w.filename == __file__ for w in rec)
            assert "OLSResults.cov_params" in str(rec[0].message)
            assert "other.columns" in str(rec[1].message)
            assert_allclose(value, positional, rtol=1e-12)
    # same order, default columns and arrays: no warning in either mode
    with option_context("future.match_labels", option):
        for r_matrix in (R, R.T.reset_index(drop=True).T, R.to_numpy()):
            value = _call_quietly(lambda r: res.cov_params(r_matrix=r), r_matrix)
            assert_allclose(value, res.cov_params(r_matrix=R.to_numpy()), rtol=1e-12)


def _fit_constrained(name, data, constraints):
    exog = data["exog"]
    if name == "GLM":
        model = sm.GLM(data["count"], exog, family=sm.families.Poisson())
        res = model.fit_constrained(constraints)
    elif name == "Poisson":
        res = sm.Poisson(data["count"], exog).fit_constrained(constraints, disp=0)
    else:
        res = sm.Logit(data["binary"], exog).fit_constrained(constraints, disp=0)
    return np.asarray(res.params)


@pytest.mark.parametrize("name", ["GLM", "Poisson", "Logit"])
@pytest.mark.parametrize("option", [False, True])
def test_fit_constrained(data, name, option):
    r_matrix = pd.DataFrame([[0.0, 1.0, 2.0]], index=["r1"], columns=NAMES)
    q_matrix = pd.Series([0.1], index=["r1"])
    r_perm = r_matrix[REORDERED]
    positional = _fit_constrained(name, data, (r_perm.to_numpy(), [0.1]))
    matched = _fit_constrained(name, data, (r_matrix.to_numpy(), [0.1]))
    assert not np.allclose(positional, matched)
    fit = _fit_constrained
    with option_context("future.match_labels", option):
        if option:
            value = _call_quietly(fit, name, data, (r_perm, q_matrix))
            assert_allclose(value, matched, rtol=1e-8)
        else:
            value, msg = _expect_warning(fit, name, data, (r_perm, q_matrix))
            assert_allclose(value, positional, rtol=1e-8)
            assert ".fit_constrained pairs labelled inputs" in msg
            assert "constraints[0].columns" in msg
        value = _call_quietly(fit, name, data, (r_matrix, q_matrix))
        assert_allclose(value, matched, rtol=1e-8)


@pytest.mark.parametrize("option", [False, True])
def test_recursive_ls(data, option):
    r_matrix = pd.DataFrame([[0.0, 1.0, 2.0]], columns=NAMES)
    r_perm = r_matrix[REORDERED]

    def fit(constraints):
        mod = sm.RecursiveLS(data["endog"], data["exog"], constraints=constraints)
        return np.asarray(mod.fit().params)

    positional = fit(r_perm.to_numpy())
    matched = fit(r_matrix.to_numpy())
    assert not np.allclose(positional, matched)
    with option_context("future.match_labels", option):
        if option:
            assert_allclose(_call_quietly(fit, r_perm), matched, rtol=1e-8)
        else:
            value, msg = _expect_warning(fit, r_perm)
            assert_allclose(value, positional, rtol=1e-8)
            assert "RecursiveLS pairs labelled inputs" in msg
            assert "constraints.columns" in msg


@pytest.mark.parametrize("option", [False, True])
def test_mixedlm_t_test(data, option):
    # a group effect, so that the variance of the random effect is not 0
    effect = np.random.default_rng(31).standard_normal(NOBS // 4)
    endog = data["endog"] + np.repeat(effect, 4)
    model = sm.MixedLM(endog, data["exog"], groups=data["groups"])
    res = model.fit()
    r_perm = R[REORDERED]
    positional = res.t_test(r_perm.to_numpy()).tvalue
    matched = res.t_test(R.to_numpy()).tvalue
    with option_context("future.match_labels", option):
        if option:
            assert_allclose(_call_quietly(res.t_test, r_perm).tvalue, matched)
        else:
            value, msg = _expect_warning(res.t_test, r_perm)
            assert_allclose(value.tvalue, positional, rtol=1e-12)
            assert "MixedLMResults.t_test" in msg


@pytest.fixture(scope="module")
def mice_results():
    rng = np.random.default_rng(4120)
    nobs = 60
    df = pd.DataFrame(
        {"x1": rng.standard_normal(nobs), "x2": rng.standard_normal(nobs)}
    )
    df["y"] = 1 + 0.5 * df.x1 - 0.3 * df.x2 + rng.standard_normal(nobs)
    df.loc[rng.choice(nobs, 6, replace=False), "x1"] = np.nan
    imp = mice.MICEData(df, rng=0)
    return mice.MICE("y ~ x1 + x2", sm.OLS, imp).fit(1, 3, use_t=False)


@pytest.mark.parametrize("method", ["t_test", "f_test", "wald_test"])
@pytest.mark.parametrize("option", [False, True])
def test_mice(mice_results, method, option):
    res = mice_results
    names = res.model.exog_names
    r_matrix = pd.DataFrame([[0.0, 1.0, 2.0]], columns=names)
    r_perm = r_matrix[names[::-1]]
    test = TESTS[method]
    positional = _call_quietly(test, res, r_perm.to_numpy())
    matched = _call_quietly(test, res, r_matrix.to_numpy())
    assert not np.allclose(positional, matched)
    with option_context("future.match_labels", option):
        if option:
            assert_allclose(_call_quietly(test, res, r_perm), matched, rtol=1e-12)
        else:
            value, msg = _expect_warning(test, res, r_perm)
            assert_allclose(value, positional, rtol=1e-12)
            assert f"MICEResults.{method} pairs labelled inputs" in msg


@pytest.mark.parametrize("option", [False, True])
def test_mv_test(data, option):
    exog = data["exog"]
    rng = np.random.default_rng(77)
    endog = pd.DataFrame(
        {
            "y1": exog["x1"] + rng.standard_normal(NOBS),
            "y2": 0.4 * exog["x2"] + rng.standard_normal(NOBS),
        }
    )
    res = _MultivariateOLS(endog, exog).fit()
    contrast = pd.DataFrame([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], columns=NAMES)
    # the same contrast with the columns in another order
    contrast_perm = contrast[REORDERED]

    def stat(contrast_l):
        return res.mv_test([("h", contrast_l)]).results["h"]["stat"].iloc[0, 0]

    positional = stat(contrast_perm.to_numpy())
    matched = stat(contrast.to_numpy())
    assert not np.isclose(positional, matched)
    assert np.isclose(stat(contrast.to_numpy()), stat(contrast))
    with option_context("future.match_labels", option):
        if option:
            assert_allclose(_call_quietly(stat, contrast_perm), matched, rtol=1e-12)
        else:
            value, msg = _expect_warning(stat, contrast_perm)
            assert_allclose(value, positional, rtol=1e-12)
            assert "mv_test pairs labelled inputs" in msg
            assert "contrast_L.columns" in msg


@pytest.fixture(scope="module")
def mv_results():
    rng = np.random.default_rng(78)
    exog = pd.DataFrame(
        {"const": 1.0, "x1": rng.standard_normal(NOBS), "x2": rng.standard_normal(NOBS)}
    )
    endog = pd.DataFrame(
        {
            "y1": exog["x1"] + rng.standard_normal(NOBS),
            "y2": 0.4 * exog["x2"] + rng.standard_normal(NOBS),
            "y3": 0.2 * exog["x1"] + rng.standard_normal(NOBS),
        }
    )
    return _MultivariateOLS(endog, exog).fit()


def _mv_test(res, transform_m):
    contrast = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    return res.mv_test([("h", contrast, transform_m)]).results["h"]


def _mv_stat(res, transform_m):
    return _mv_test(res, transform_m)["stat"].iloc[0, 0]


ENDOG_NAMES = ["y1", "y2", "y3"]
M_SQUARE = np.array([[1.0, 0.0, 0.5], [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]])
M_TALL = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])


@pytest.mark.parametrize(
    "transform_m",
    [
        pd.DataFrame(M_SQUARE, index=ENDOG_NAMES, columns=["a", "b", "c"]),
        pd.DataFrame(M_TALL, index=ENDOG_NAMES, columns=["d1", "d2"]),
        pd.DataFrame(M_TALL),
    ],
    ids=["square", "string-columns", "default-labels"],
)
def test_mv_test_dataframe_transform(mv_results, transform_m):
    # a DataFrame M is the matrix M; one whose columns are strings was read
    # as linear combinations and transposed, and other DataFrames raised
    expected = _mv_test(mv_results, transform_m.to_numpy())
    result = _call_quietly(_mv_test, mv_results, transform_m)
    assert_allclose(result["transform_M"], transform_m.to_numpy())
    assert_allclose(result["stat"].to_numpy(), expected["stat"].to_numpy())


@pytest.mark.parametrize("option", [False, True])
def test_mv_test_dataframe_transform_rows(mv_results, option):
    transform_m = pd.DataFrame(M_TALL, index=ENDOG_NAMES, columns=["d1", "d2"])
    # the same rows in another order
    transform_perm = transform_m.iloc[[2, 0, 1]]
    positional = _mv_stat(mv_results, transform_perm.to_numpy())
    matched = _mv_stat(mv_results, M_TALL)
    assert not np.isclose(positional, matched)
    other = transform_m.set_axis(["a", "b", "c"])
    with option_context("future.match_labels", option):
        for same in (transform_m, transform_m.reset_index(drop=True)):
            assert_allclose(_call_quietly(_mv_stat, mv_results, same), matched)
        if option:
            value = _call_quietly(_mv_stat, mv_results, transform_perm)
            assert_allclose(value, matched, rtol=1e-12)
            with pytest.raises(ValueError, match="different labels"):
                _mv_stat(mv_results, other)
        else:
            value, msg = _expect_warning(_mv_stat, mv_results, transform_perm)
            assert_allclose(value, positional, rtol=1e-12)
            assert "mv_test pairs labelled inputs" in msg
            assert "transform_M.index" in msg
            value, _ = _expect_warning(_mv_stat, mv_results, other, match="will raise")
            assert_allclose(value, matched, rtol=1e-12)


def _mv_contrast_stat(res, contrast_l):
    return res.mv_test([("h", contrast_l)]).results["h"]["stat"].to_numpy()


@pytest.mark.parametrize("option", [False, True])
def test_mv_test_contrast_integer_labels(mv_results, option):
    # a DataFrame contrast_L whose column labels are not strings is the
    # matrix L; it raised because it is not an ndarray
    contrast = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    expected = _mv_contrast_stat(mv_results, contrast)
    shuffled = pd.DataFrame(contrast, columns=[2, 0, 1])
    with option_context("future.match_labels", option):
        result = _call_quietly(_mv_contrast_stat, mv_results, pd.DataFrame(contrast))
        assert_allclose(result, expected)
        # integer labels other than the default are not the names of exog
        if option:
            with pytest.raises(ValueError, match="different labels"):
                _mv_contrast_stat(mv_results, shuffled)
        else:
            value, msg = _expect_warning(
                _mv_contrast_stat, mv_results, shuffled, match="will raise"
            )
            assert_allclose(value, expected)
            assert "contrast_L.columns" in msg
    with pytest.raises(ValueError):
        _mv_contrast_stat(mv_results, pd.DataFrame(contrast[:, :2]))


@pytest.mark.parametrize("option", [False, True])
def test_gee_constraint(data, option):
    lhs = pd.DataFrame([[0.0, 1.0, 2.0]], index=["r1"], columns=NAMES)
    rhs = pd.Series([0.1], index=["r1"])
    lhs_perm = lhs[REORDERED]

    def fit(constraint):
        model = sm.GEE(
            data["endog"], data["exog"], groups=data["groups"], constraint=constraint
        )
        return np.asarray(model.fit().params)

    positional = fit((lhs_perm.to_numpy(), rhs.to_numpy()))
    matched = fit((lhs.to_numpy(), rhs.to_numpy()))
    assert not np.allclose(positional, matched)
    with option_context("future.match_labels", option):
        if option:
            assert_allclose(_call_quietly(fit, (lhs_perm, rhs)), matched, rtol=1e-8)
            with pytest.raises(ValueError, match="different labels"):
                fit((lhs, rhs.set_axis(["r9"])))
        else:
            value, msg = _expect_warning(fit, (lhs_perm, rhs))
            assert_allclose(value, positional, rtol=1e-8)
            assert "GEE pairs labelled inputs" in msg
            assert "constraint[0].columns" in msg
        assert_allclose(_call_quietly(fit, (lhs, rhs)), matched, rtol=1e-8)
