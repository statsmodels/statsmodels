"""
Statistics functions with pandas data of nullable dtypes, issue #12267

pandas dtypes that hold missing values as ``pd.NA`` (``Float64``, ``Int64``,
the pyarrow dtypes, ...) give the results of float64 data with NaN in the
same places. A DataFrame with two or more such columns is an object array
for ``np.asarray``, also without missing values.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.stats import (
    contingency_tables,
    correlation_tools,
    covariance,
    diagnostic,
    dist_dependence_measures,
    gof,
    inter_rater,
    moment_helpers,
    multitest,
    multivariate,
)
from statsmodels.stats.anova import AnovaRM


def _frame(nobs, k_vars, seed, missing=(), high=10):
    # small non-negative integers stored as float64, which every nullable
    # dtype holds exactly, with nan at the positions in missing
    rng = np.random.default_rng(seed)
    values = rng.integers(0, high, size=(nobs, k_vars)).astype(float)
    data = pd.DataFrame(values, columns=[f"x{i}" for i in range(k_vars)])
    for row, col in missing:
        data.iloc[row, col] = np.nan
    return data


def _flatten(result):
    # the values of a result or of a tuple of results, which must not be an
    # object array as np.asarray of a frame with nullable dtypes is
    parts = result if isinstance(result, tuple) else (result,)
    values = [np.asarray(part) for part in parts]
    assert all(value.dtype != object for value in values)
    return np.concatenate([np.ravel(value.astype(float)) for value in values])


# A correlation matrix that is not positive semidefinite and a covariance
# matrix, both with integer values
NOT_PSD_CORR = pd.DataFrame([[1.0, 1, 0], [1, 1, 1], [0, 1, 1]])
NOT_PSD_COV = pd.DataFrame([[2.0, 3, 0], [3, 2, 3], [0, 3, 2]])
COV = pd.DataFrame([[4.0, 2, 1], [2, 3, 1], [1, 1, 2]])
CORR_MISSING = NOT_PSD_CORR.mask(np.eye(3, k=2, dtype=bool))


@pytest.mark.parametrize("cls", ["Table", "SquareTable", "Table2x2"])
def test_contingency_table_missing(nullable_dtype, cls):
    table = pd.DataFrame([[5.0, 3, 2], [2, 6, 4], [1, 2, 8]])
    if cls == "Table2x2":
        table = table.iloc[:2, :2].copy()
    table.iloc[0, 1] = np.nan
    cls = getattr(contingency_tables, cls)
    with pytest.raises(ValueError, match="must be finite"):
        cls(table)
    with pytest.raises(ValueError, match="must be finite"):
        cls(table.astype(nullable_dtype))


def test_cochrans_q(nullable_dtype):
    x = _frame(20, 3, 0, missing=[(0, 1), (5, 2)], high=2)
    # the missing values make the statistic 0/0
    with np.errstate(invalid="ignore"):
        expected = contingency_tables.cochrans_q(x)
        result = contingency_tables.cochrans_q(x.astype(nullable_dtype))
    assert_allclose(_flatten(result), _flatten(expected), rtol=1e-12)


CORRELATION_TOOLS = {
    "corr_clipped": lambda c: correlation_tools.corr_clipped(c(NOT_PSD_CORR)),
    "cov_nearest": lambda c: correlation_tools.cov_nearest(
        c(NOT_PSD_COV), return_all=True
    ),
    "cov_nearest-nearest": lambda c: correlation_tools.cov_nearest(
        c(NOT_PSD_COV), method="nearest"
    ),
    "kernel_covariance": lambda c: correlation_tools.kernel_covariance(
        c(_frame(30, 2, 1, missing=[(3, 0)])),
        c(_frame(30, 2, 2)),
        np.arange(30) % 3,
    )(np.array([3.0, 4.0]), np.array([4.0, 5.0])),
    "corr_rank": lambda c: covariance.corr_rank(c(_frame(20, 2, 3, [(0, 1)]))),
    "corr_normal_scores": lambda c: covariance.corr_normal_scores(
        c(_frame(20, 2, 3, [(0, 1)]))
    ),
    "corr_quadrant": lambda c: covariance.corr_quadrant(
        c(_frame(20, 2, 3, [(0, 1)])), normalize=True
    ),
    "transform_corr_normal-kendall": lambda c: covariance.transform_corr_normal(
        c(CORR_MISSING), "kendall", return_var=True
    ),
    "transform_corr_normal-quadrant": lambda c: covariance.transform_corr_normal(
        c(CORR_MISSING), "quadrant", return_var=True
    ),
    "cov2corr": lambda c: moment_helpers.cov2corr(c(COV), return_std=True),
    "corr2cov": lambda c: moment_helpers.corr2cov(
        c(NOT_PSD_CORR), c(pd.Series([1.0, 2, 3]))
    ),
    "se_cov": lambda c: moment_helpers.se_cov(c(COV)),
}


@pytest.mark.parametrize("func", list(CORRELATION_TOOLS))
def test_correlation_and_covariance(nullable_dtype, func):
    call = CORRELATION_TOOLS[func]
    expected = call(lambda data: data)
    result = call(lambda data: data.astype(nullable_dtype))
    assert_allclose(_flatten(result), _flatten(expected), rtol=1e-12)


def test_het_goldfeldquandt(nullable_dtype):
    data = _frame(40, 3, 4)
    y = data["x0"]
    x = data[["x1", "x2"]].assign(const=1.0)
    expected = diagnostic.het_goldfeldquandt(y, x, result_object=True)
    result = diagnostic.het_goldfeldquandt(
        y.astype(nullable_dtype), x.astype(nullable_dtype), result_object=True
    )
    assert_allclose(_flatten(result[:2]), _flatten(expected[:2]), rtol=1e-12)


@pytest.mark.parametrize(
    "func",
    [
        "distance_covariance",
        "distance_correlation",
        "distance_variance",
        "distance_statistics",
        "distance_covariance_test",
    ],
)
def test_distance_dependence(nullable_dtype, func):
    x = _frame(20, 2, 5, missing=[(0, 1)])
    y = _frame(20, 2, 6)
    func = getattr(dist_dependence_measures, func)
    args = (x,) if func is dist_dependence_measures.distance_variance else (x, y)
    kwargs = {"method": "asym"} if "test" in func.__name__ else {}
    expected = func(*args, **kwargs)
    result = func(*(arg.astype(nullable_dtype) for arg in args), **kwargs)
    if "test" in func.__name__:
        expected, result = expected[:2], result[:2]
    assert_allclose(_flatten(result), _flatten(expected), rtol=1e-12)


GOF = {
    "chisquare": lambda c: gof.chisquare(c(_frame(5, 2, 7, [(0, 1)])) + 1),
    "chisquare-f_exp": lambda c: gof.chisquare(
        _frame(5, 2, 7) + 1, c(_frame(5, 2, 8, [(1, 0)]) + 1)
    ),
    "chisquare_effectsize": lambda c: gof.chisquare_effectsize(
        c(_frame(5, 2, 7, [(0, 1)]) + 1), c(_frame(5, 2, 8) + 1)
    ),
    # the rows of expected are in another order, paired by position
    "powerdiscrepancy": lambda c: gof.powerdiscrepancy(
        c(_frame(5, 2, 7) + 1),
        c(_frame(5, 2, 7).iloc[::-1].reset_index(drop=True) + 1),
    ),
}


@pytest.mark.parametrize("func", list(GOF))
def test_gof(nullable_dtype, func):
    call = GOF[func]
    expected = call(lambda data: data)
    result = call(lambda data: data.astype(nullable_dtype))
    assert_allclose(_flatten(result), _flatten(expected), rtol=1e-12)


def test_powerdiscrepancy_missing(nullable_dtype):
    observed = _frame(5, 2, 7, missing=[(0, 1)]) + 1
    expected = _frame(5, 2, 8) + 1
    msg = "observed and expected need to have the same number"
    with pytest.raises(ValueError, match=msg):
        gof.powerdiscrepancy(observed, expected)
    with pytest.raises(ValueError, match=msg):
        gof.powerdiscrepancy(observed.astype(nullable_dtype), expected)


def test_fleiss_kappa_missing(nullable_dtype):
    table = pd.DataFrame([[2.0, 1, 0], [0, 3, 0], [1, 1, 1], [0, 0, 3]])
    table.iloc[0, 1] = np.nan
    msg = "must have the same number of ratings"
    with pytest.raises(ValueError, match=msg):
        inter_rater.fleiss_kappa(table)
    with pytest.raises(ValueError, match=msg):
        inter_rater.fleiss_kappa(table.astype(nullable_dtype))


def test_aggregate_raters(nullable_dtype):
    ratings = _frame(10, 3, 9, missing=[(0, 1), (4, 2)], high=4)
    expected = inter_rater.aggregate_raters(ratings)
    result = inter_rater.aggregate_raters(ratings.astype(nullable_dtype))
    assert_allclose(result[0], expected[0], rtol=1e-12)
    assert result[1].dtype == np.float64
    assert_allclose(result[1], expected[1], rtol=1e-12)


def test_null_distribution(nullable_dtype):
    zscores = _frame(60, 1, 10)["x0"]
    expected = multitest.NullDistribution(zscores, null_lb=2, null_ub=7)
    result = multitest.NullDistribution(
        zscores.astype(nullable_dtype), null_lb=2, null_ub=7
    )
    for attr in ["mean", "sd", "null_proportion"]:
        assert_allclose(getattr(result, attr), getattr(expected, attr), rtol=1e-12)


def test_null_distribution_missing(nullable_dtype):
    zscores = _frame(60, 1, 10, missing=[(0, 0), (7, 0)])["x0"]
    with pytest.raises(ValueError, match="zscores contains NaN"):
        multitest.NullDistribution(zscores.astype(nullable_dtype))


MULTIVARIATE = {
    "confint_mvmean_fromstats": lambda c: multivariate.confint_mvmean_fromstats(
        c(pd.Series([3.0, 4, 5])), c(COV), 20, ddof=1
    ),
    "test_cov_spherical": lambda c: multivariate.test_cov_spherical(c(COV), 20),
    "test_cov_diagonal": lambda c: multivariate.test_cov_diagonal(c(COV), 20),
    "test_cov_blockdiagonal": lambda c: multivariate.test_cov_blockdiagonal(
        c(COV), 20, [1, 2]
    ),
    "test_cov_oneway": lambda c: multivariate.test_cov_oneway(
        [c(COV), c(COV + np.eye(3))], [20, 25]
    ),
}


@pytest.mark.parametrize("func", list(MULTIVARIATE))
def test_multivariate(nullable_dtype, func):
    call = MULTIVARIATE[func]
    expected = call(lambda data: data)
    result = call(lambda data: data.astype(nullable_dtype))
    if func != "confint_mvmean_fromstats":
        expected = (expected.statistic, expected.pvalue)
        result = (result.statistic, result.pvalue)
    assert_allclose(_flatten(result), _flatten(expected), rtol=1e-12)


@pytest.mark.parametrize("aggregate", [False, True])
def test_anova_rm(nullable_dtype, aggregate):
    data = _frame(24, 1, 11)
    data.columns = ["y"]
    data["cond"] = np.repeat(["a", "b", "c"], 8)
    data["subject"] = np.tile(np.arange(8), 3)
    kwargs = {}
    if aggregate:
        # two observations per subject and cell, one of them missing
        data = pd.concat([data, data.assign(y=data["y"] + 1)], ignore_index=True)
        data.iloc[0, 0] = np.nan
        kwargs = {"aggregate_func": "mean"}
    expected = AnovaRM(data, "y", "subject", within=["cond"], **kwargs).fit()
    data = data.astype({"y": nullable_dtype})
    result = AnovaRM(data, "y", "subject", within=["cond"], **kwargs).fit()
    assert_allclose(result.anova_table, expected.anova_table, rtol=1e-12)
