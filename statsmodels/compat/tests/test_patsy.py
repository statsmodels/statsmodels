from statsmodels.compat.patsy import get_all_sorted_knots

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest


def _knots(x, n_inner_knots):
    # The arguments CyclicCubicSplines passes, with n_inner_knots = df - 1
    return get_all_sorted_knots(
        x,
        n_inner_knots=n_inner_knots,
        inner_knots=None,
        lower_bound=None,
        upper_bound=None,
    )


@pytest.mark.parametrize(
    "n_inner_knots, expected",
    [
        (1, [0.0, 5.0, 10.0]),
        (3, [0.0, 2.5, 5.0, 7.5, 10.0]),
        (4, [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]),
    ],
)
def test_get_all_sorted_knots(n_inner_knots, expected):
    # The minimum, the maximum and equally spaced percentiles in between
    x = np.array([7.0, 3.0, 10.0, 0.0, 1.0, 9.0, 4.0, 6.0, 2.0, 8.0, 5.0])
    assert_allclose(_knots(x, n_inner_knots), expected, rtol=1e-15)


def test_get_all_sorted_knots_ties():
    # The percentiles are those of the distinct values: the median of x is 0
    x = np.repeat([0.0, 1.0, 2.0, 3.0, 4.0], [10, 1, 1, 1, 1])
    assert_allclose(_knots(x, 1), [0.0, 2.0, 4.0], rtol=1e-15)
    assert_allclose(_knots(x, 3), [0.0, 1.0, 2.0, 3.0, 4.0], rtol=1e-15)


@pytest.mark.parametrize("n_inner_knots", [1, 2, 3, 5, 9])
def test_get_all_sorted_knots_patsy(n_inner_knots):
    # The function is vendored from patsy
    mgcv_cubic_splines = pytest.importorskip("patsy.mgcv_cubic_splines")
    rng = np.random.default_rng(n_inner_knots)
    x = np.round(rng.uniform(-3.0, 7.0, size=60), 1)
    expected = mgcv_cubic_splines._get_all_sorted_knots(
        x, n_inner_knots=n_inner_knots
    )
    assert_allclose(_knots(x, n_inner_knots), expected, rtol=1e-15)


def test_patsy_categorical_dtype():
    # statsmodels.formula patches patsy's check of the categorical dtype.
    # The check must recognize a pandas categorical without a warning.
    pytest.importorskip("patsy")
    import patsy

    import statsmodels.formula.api  # noqa: F401

    categorical = pd.Categorical(["a", "c", "a", "b"], categories=["b", "a", "c"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        is_cat = patsy.util.safe_is_pandas_categorical_dtype
        assert is_cat(categorical.dtype)
        assert is_cat(pd.CategoricalDtype(["x", "y"]))
        assert not is_cat(np.dtype(float))
        assert not is_cat(np.dtype(object))
        assert not is_cat(pd.Int64Dtype())
        data = pd.DataFrame({"g": categorical})
        design = patsy.dmatrix("g", data, return_type="dataframe")
    # Treatment coding with the categories in their order, "b" the reference
    assert list(design.columns) == ["Intercept", "g[T.a]", "g[T.c]"]
    expected = [[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    assert_allclose(design.to_numpy(), expected, rtol=1e-15)
