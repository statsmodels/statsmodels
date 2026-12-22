"""
Robust estimators with pandas data of nullable dtypes, issue #12267

pandas dtypes that hold missing values as ``pd.NA`` (``Float64``, ``Int64``,
the pyarrow dtypes, ...) give the results of float64 data with NaN in the
same places. A DataFrame with two or more such columns is an object array
for ``np.asarray``, also without missing values.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.robust import covariance, norms, scale


def _frame(nobs, k_vars, seed, missing=(), high=100):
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


def _mean_cov(res):
    return res.mean, res.cov


COV = np.array([[900.0, 100, 0], [100, 800, 200], [0, 200, 700]])

# Functions that return nan for the variables or observations with nan
PROPAGATE_NAN = {
    "median": covariance.median,
    "mahalanobis": lambda x: covariance.mahalanobis(x, cov=COV),
    "scale_trimmed": lambda x: scale.scale_trimmed(x, 0.2)[:2],
    "scale_tau": scale.scale_tau,
}


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("func", list(PROPAGATE_NAN))
def test_propagate_nan(nullable_dtype, func, missing):
    x = _frame(30, 3, 0, missing=[(1, 0), (6, 2)] if missing else ())
    call = PROPAGATE_NAN[func]
    expected = call(x)
    result = call(x.astype(nullable_dtype))
    assert_allclose(_flatten(result), _flatten(expected), rtol=1e-12)


# Estimators that need data without nan
ESTIMATORS = {
    "CovDetMCD": lambda x: _mean_cov(covariance.CovDetMCD(x).fit(h=30)),
    "CovDetS": lambda x: _mean_cov(covariance.CovDetS(x).fit()),
    "CovDetMM": lambda x: _mean_cov(covariance.CovDetMM(x).fit()),
    "Huber": scale.Huber(),
    "estimate_location": lambda x: norms.estimate_location(x, 25.0),
}


@pytest.mark.parametrize("func", list(ESTIMATORS))
def test_estimators(nullable_dtype, func):
    x = _frame(40, 3, 1)
    call = ESTIMATORS[func]
    expected = call(x)
    result = call(x.astype(nullable_dtype))
    assert_allclose(_flatten(result), _flatten(expected), rtol=1e-12)


@pytest.mark.parametrize("func", ["Huber", "estimate_location"])
def test_estimators_missing(nullable_dtype, func):
    # the iterations do not converge with nan
    x = _frame(40, 3, 1, missing=[(1, 0), (6, 2)])
    call = ESTIMATORS[func]
    with pytest.raises(ValueError, match="failed to converge"):
        call(x)
    with pytest.raises(ValueError, match="failed to converge"):
        call(x.astype(nullable_dtype))
