"""
Statistics functions with pandas data of nullable dtypes, issue #12267

The functions of nonparametric, oaxaca, robust_compare, stattools and
weightstats. pandas dtypes that hold missing values as ``pd.NA``
(``Float64``, ``Int64``, the pyarrow dtypes, ...) give the results of float64
data with NaN in the same places. A DataFrame with two or more such columns
is an object array for ``np.asarray``, also without missing values.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.stats import nonparametric, robust_compare, stattools, weightstats
from statsmodels.stats.oaxaca import OaxacaBlinder
from statsmodels.tools.sm_exceptions import MissingDataError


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


# Two samples with a missing value in the second column, so that the results
# of the first column are numbers and those of the second nan. With a missing
# value, Float32 data are converted to float64 as well.
X1 = _frame(20, 2, 0, missing=[(0, 1)])
X2 = _frame(15, 2, 1, missing=[(3, 1)])


def _rank_compare(c):
    res = nonparametric.rank_compare_2indep(c(X1), c(X2))
    return res.statistic, res.pvalue, res.prob1, res.var_prob, res.df


def _trimmed_mean(c):
    tm = robust_compare.TrimmedMean(c(X1), 0.1)
    return tm.mean_trimmed, tm.mean_winsorized, tm.std_mean_trimmed, *tm.ttest_mean()


def _descr_stats(c):
    d = weightstats.DescrStatsW(c(X1), weights=np.arange(1.0, 21.0))
    return d.mean, d.var, d.std_mean, *d.ttest_mean(4)


CALLS = {
    "rankdata_2samp": lambda c: nonparametric.rankdata_2samp(c(X1), c(X2)),
    "rank_compare_2indep": _rank_compare,
    "trimboth": lambda c: robust_compare.trimboth(c(X1), 0.1),
    "trim_mean": lambda c: robust_compare.trim_mean(c(X1), 0.1),
    "TrimmedMean": _trimmed_mean,
    "scale_transform-median": lambda c: robust_compare.scale_transform(c(X1)),
    "scale_transform-trimmed": lambda c: robust_compare.scale_transform(
        c(X1), center="trimmed"
    ),
    "omni_normtest": lambda c: stattools.omni_normtest(c(X1)),
    "jarque_bera": lambda c: stattools.jarque_bera(c(X1)),
    "medcouple": lambda c: stattools.medcouple(c(X1)),
    "DescrStatsW": _descr_stats,
    "ttest_ind": lambda c: weightstats.ttest_ind(c(X1), c(X2)),
    "ztest": lambda c: weightstats.ztest(c(X1), c(X2)),
    "zconfint": lambda c: weightstats.zconfint(c(X1), c(X2)),
    "ztost": lambda c: weightstats.ztost(c(X1), -1, 1, c(X2)),
}


@pytest.mark.parametrize("func", list(CALLS))
def test_nullable_dtype(nullable_dtype, func):
    call = CALLS[func]
    expected = call(lambda data: data)
    result = call(lambda data: data.astype(nullable_dtype))
    assert_allclose(_flatten(result), _flatten(expected), rtol=1e-12)


def _oaxaca_data(missing=()):
    data = _frame(40, 3, 2, missing=missing)
    data["group"] = np.arange(40.0) % 2
    return data["x0"], data[["x1", "x2", "group"]]


@pytest.mark.parametrize("hasconst", [True, False])
def test_oaxaca_blinder(nullable_dtype, hasconst):
    endog, exog = _oaxaca_data()
    if hasconst:
        exog = exog.assign(const=1.0)
    model = OaxacaBlinder(endog, exog, "group", hasconst=hasconst)
    expected = (model.two_fold().params, model.three_fold().params)
    model = OaxacaBlinder(
        endog.astype(nullable_dtype),
        exog.astype(nullable_dtype),
        "group",
        hasconst=hasconst,
    )
    result = (model.two_fold().params, model.three_fold().params)
    assert_allclose(_flatten(result), _flatten(expected), rtol=1e-12)


def test_oaxaca_blinder_missing(nullable_dtype):
    endog, exog = _oaxaca_data(missing=[(3, 1)])
    with pytest.raises(MissingDataError):
        OaxacaBlinder(endog, exog, "group")
    with pytest.raises(MissingDataError):
        OaxacaBlinder(endog, exog.astype(nullable_dtype), "group")
