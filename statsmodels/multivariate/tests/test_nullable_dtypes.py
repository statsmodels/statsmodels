"""
Multivariate models with pandas data of nullable dtypes, issue #12267

pandas dtypes that hold missing values as ``pd.NA`` (``Float64``, ``Int64``,
the pyarrow dtypes, ...) give the results of float64 data with NaN in the
same places. A DataFrame with two or more such columns is an object array
for ``np.asarray``, also without missing values.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.multivariate.factor import Factor
from statsmodels.multivariate.multivariate_ols import MultivariateLS


def _frame(nobs, k_vars, seed, missing=()):
    # small non-negative integers stored as float64, which every nullable
    # dtype holds exactly, with nan at the positions in missing
    rng = np.random.default_rng(seed)
    values = rng.integers(0, 10, size=(nobs, k_vars)).astype(float)
    data = pd.DataFrame(values, columns=[f"x{i}" for i in range(k_vars)])
    for row, col in missing:
        data.iloc[row, col] = np.nan
    return data


def _values(result):
    # np.asarray of a frame with nullable dtypes is an object array
    result = np.asarray(result)
    assert result.dtype != object
    return result


def test_multivariate_ls_predict(nullable_dtype):
    endog = _frame(30, 3, 0, missing=[(2, 0), (5, 2)])
    exog = _frame(30, 2, 1, missing=[(7, 1)]).assign(const=1.0)
    exog_new = _frame(6, 2, 2, missing=[(1, 0)]).assign(const=1.0)

    def predict(convert):
        mod = MultivariateLS(convert(endog), convert(exog), missing="drop")
        params = mod.fit(use_endog_names=True).params.to_numpy()
        return mod.predict(params, exog=convert(exog_new))

    expected = predict(lambda data: data)
    result = predict(lambda data: data.astype(nullable_dtype))
    assert np.isnan(expected[1]).all()
    assert_allclose(_values(result), expected, rtol=1e-12)


@pytest.mark.parametrize("transform", [True, False])
def test_factor_scoring(nullable_dtype, transform):
    endog = _frame(30, 4, 3, missing=[(4, 1)])
    endog_new = _frame(8, 4, 4, missing=[(1, 0), (5, 3)])

    def scores(convert):
        res = Factor(convert(endog), n_factor=2).fit()
        return res.factor_scoring(convert(endog_new), transform=transform)

    expected = scores(lambda data: data)
    result = scores(lambda data: data.astype(nullable_dtype))
    assert np.isnan(expected[[1, 5]]).all()
    assert_allclose(_values(result), expected, rtol=1e-12)


def test_factor_corr(nullable_dtype):
    if pd.api.types.is_integer_dtype(pd.api.types.pandas_dtype(nullable_dtype)):
        pytest.skip("a correlation matrix does not have integer values")
    # correlations that float32 holds exactly
    corr = pd.DataFrame(
        [[1.0, 0.5, 0.25], [0.5, 1.0, 0.375], [0.25, 0.375, 1.0]],
        columns=["a", "b", "c"],
    )
    expected = Factor(corr=corr, n_factor=1).fit()
    result = Factor(corr=corr.astype(nullable_dtype), n_factor=1).fit()
    assert_allclose(result.loadings, expected.loadings, rtol=1e-12)
    assert list(result.model.endog_names) == ["a", "b", "c"]
