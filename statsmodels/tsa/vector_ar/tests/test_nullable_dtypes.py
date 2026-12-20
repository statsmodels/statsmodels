"""
Tests of pandas data with nullable dtypes in the VECM functions

Columns with a nullable dtype, such as ``Float64``, ``Int64`` or a pyarrow
dtype, hold missing values as ``pd.NA``. Such data must give the results of
the float64 data with NaN in the same places, see issue #12267.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.tools.sm_exceptions import MissingDataError, ValueWarning
from statsmodels.tsa.vector_ar.vecm import (
    VECM,
    coint_johansen,
    select_coint_rank,
    select_order,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(12267)
    # Random walks of small non-negative integers (at most 200), which every
    # nullable dtype holds exactly
    endog = pd.DataFrame(
        rng.integers(0, 5, size=(50, 3)).cumsum(0).astype(float),
        columns=["y1", "y2", "y3"],
    )
    exog = pd.DataFrame(
        rng.integers(0, 10, size=(50, 2)).astype(float), columns=["x1", "x2"]
    )
    exog_fc = pd.DataFrame(
        rng.integers(0, 10, size=(5, 2)).astype(float), columns=["x1", "x2"]
    )
    return endog, exog, exog_fc


def _coint_johansen(endog):
    res = coint_johansen(endog, 0, 1)
    return res.lr1, res.lr2, res.eig, res.evec


def _select_coint_rank(endog):
    res = select_coint_rank(endog, 0, 1)
    return res.rank, res.test_stats, res.crit_vals


@pytest.mark.parametrize("func", [_coint_johansen, _select_coint_rank])
def test_johansen(data, nullable_dtype, func):
    endog = data[0]
    expected = func(endog)
    result = func(endog.astype(nullable_dtype))
    for res, exp in zip(result, expected, strict=True):
        assert_allclose(res, exp, rtol=1e-12)


@pytest.mark.parametrize("func", [_coint_johansen, _select_coint_rank])
def test_johansen_missing(data, nullable_dtype, func):
    endog = data[0]
    endog.iloc[[5, 20], [0, 2]] = np.nan
    with pytest.raises(ValueError) as expected:
        func(endog)
    with pytest.raises(expected.type):
        func(endog.astype(nullable_dtype))


@pytest.mark.parametrize("arg", ["exog", "exog_coint"])
def test_select_order(data, nullable_dtype, arg):
    endog, exog, _ = data
    # with an ndarray endog, the object array of the exog terms raised
    endog = endog.to_numpy()
    expected = select_order(endog, 3, **{arg: exog})
    result = select_order(endog, 3, **{arg: exog.astype(nullable_dtype)})
    for key, value in expected.ics.items():
        assert_allclose(result.ics[key], value, rtol=1e-12)
    assert result.selected_orders == expected.selected_orders


@pytest.mark.parametrize("arg", ["exog", "exog_coint"])
def test_select_order_missing(data, nullable_dtype, arg):
    endog, exog, _ = data
    exog.iloc[[5, 20], 0] = np.nan
    with pytest.raises(MissingDataError):
        select_order(endog, 3, **{arg: exog})
    with pytest.raises(MissingDataError):
        select_order(endog, 3, **{arg: exog.astype(nullable_dtype)})


def _fit_vecm(endog, exog_coint, missing):
    if missing == "none":
        return VECM(endog, exog_coint=exog_coint).fit()
    # the index without the dropped rows is not supported for forecasting
    with pytest.warns(ValueWarning, match="unsupported index"):
        return VECM(endog, exog_coint=exog_coint, missing=missing).fit()


@pytest.mark.parametrize("missing", ["none", "drop"])
def test_vecm_exog_coint(data, nullable_dtype, missing):
    endog, exog, _ = data
    if missing == "drop":
        exog.iloc[[5, 20], [0, 1]] = np.nan
    expected = _fit_vecm(endog, exog, missing)
    result = _fit_vecm(endog, exog.astype(nullable_dtype), missing)
    for attr in ("alpha", "beta", "gamma", "det_coef_coint", "sigma_u", "llf"):
        assert_allclose(getattr(result, attr), getattr(expected, attr), rtol=1e-12)


@pytest.mark.parametrize("alpha", [None, 0.05])
@pytest.mark.parametrize("arg", ["exog", "exog_coint"])
def test_vecm_predict(data, nullable_dtype, arg, alpha):
    endog, exog, exog_fc = data
    res = VECM(endog, **{arg: exog}).fit()
    # NaN in a future value gives NaN forecasts from that period on
    exog_fc.iloc[3, 0] = np.nan
    expected = res.predict(5, alpha=alpha, **{f"{arg}_fc": exog_fc})
    fc = exog_fc.astype(nullable_dtype)
    result = res.predict(5, alpha=alpha, **{f"{arg}_fc": fc})
    assert_allclose(result, expected, rtol=1e-12)
