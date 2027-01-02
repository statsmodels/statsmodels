"""
The shortcuts in statsmodels.stats._fast_dist give the results of scipy.stats
"""

import itertools

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

from statsmodels.stats import _fast_dist

X = [-np.inf, -1e308, -40.0, -8.0, -1.3, -0.0, 0.0, 1e-300, 0.5, 1.3, 8.0, 40.0,
     1e154, 1e308, np.inf, np.nan]  # fmt: skip
Q = [-1.0, -0.0, 0.0, 1e-308, 1e-20, 0.025, 0.5, 0.975, 1 - 1e-16, 1.0, 1.5,
     np.inf, np.nan]  # fmt: skip
DF = [-1.0, 0.0, 0.5, 1.0, 7.3, 58, 1e5, 1e100, np.inf, np.nan]

FUNCTIONS = {
    "norm_cdf": (stats.norm.cdf, [X]),
    "norm_sf": (stats.norm.sf, [X]),
    "norm_ppf": (stats.norm.ppf, [Q]),
    "norm_isf": (stats.norm.isf, [Q]),
    "t_cdf": (stats.t.cdf, [X, DF]),
    "t_sf": (stats.t.sf, [X, DF]),
    "t_ppf": (stats.t.ppf, [Q, DF]),
    "t_isf": (stats.t.isf, [Q, DF]),
    "chi2_sf": (stats.chi2.sf, [X, DF]),
    "f_sf": (stats.f.sf, [X, DF, DF]),
}


def check(res, expected):
    assert type(res) is type(expected)
    assert np.asarray(res).dtype == np.asarray(expected).dtype
    assert np.shape(res) == np.shape(expected)
    assert_allclose(res, expected, rtol=1e-13)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_scalars(name):
    func = getattr(_fast_dist, name)
    reference, grids = FUNCTIONS[name]
    for args in itertools.product(*grids):
        args = [np.float64(arg) for arg in args]
        check(func(*args), reference(*args))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_arrays(name):
    func = getattr(_fast_dist, name)
    reference, grids = FUNCTIONS[name]
    # each argument along its own axis, so that the arguments broadcast
    args = np.ix_(*[np.array(grid, dtype=float) for grid in grids])
    check(func(*args), reference(*args))
    # arguments inside the domain of the shortcut, as arrays, lists and Series
    inside = [np.array([0.025, 0.5, 0.975])]
    inside += [np.array([1, 7, 58])] * (len(grids) - 1)
    for convert in (np.asarray, np.ndarray.tolist, pd.Series):
        args = [convert(arg) for arg in inside]
        check(func(*args), reference(*args))


@pytest.mark.parametrize("dtype", [np.float32, np.int64, bool])
@pytest.mark.parametrize("name", FUNCTIONS)
def test_other_dtypes(name, dtype):
    func = getattr(_fast_dist, name)
    reference, grids = FUNCTIONS[name]
    x = np.array([0, 1, 1], dtype=dtype)
    df = [np.float32(7.5)] * (len(grids) - 1)
    check(func(x, *df), reference(x, *df))
