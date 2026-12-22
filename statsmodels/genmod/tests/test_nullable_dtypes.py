"""
Pandas dtypes that hold missing values as ``pd.NA`` in genmod, issue #12267

Data with a nullable or pyarrow dtype (``Float64``, ``Int64``,
``double[pyarrow]``, ...) must give the results of the float64 data, with
``pd.NA`` handled like NaN.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.genmod import families
from statsmodels.genmod.generalized_estimating_equations import (
    GEE,
    NominalGEE,
    OrdinalGEE,
)
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.tools.sm_exceptions import MissingDataError


@pytest.mark.parametrize("which", ["mean", "linear"])
@pytest.mark.parametrize("model_class", [GLM, GEE])
def test_predict(nullable_dtype, model_class, which):
    # exog of model.predict as a frame and offset as a Series, with missing
    # values in both
    rng = np.random.default_rng(12267)
    n = 40
    endog = rng.integers(0, 10, size=n).astype(float)
    exog = np.column_stack((np.ones(n), rng.integers(0, 10, size=(n, 2))))
    groups = np.repeat(np.arange(10), 4)
    args = (groups,) if model_class is GEE else ()
    model = model_class(endog, exog, *args, family=families.Poisson())

    exog_new = pd.DataFrame(
        np.column_stack((np.ones(10), rng.integers(0, 10, size=(10, 2)))),
        columns=["const", "x1", "x2"],
    )
    exog_new.iloc[2, 1] = np.nan
    offset = pd.Series(rng.integers(0, 3, size=10).astype(float))
    offset.iloc[5] = np.nan
    params = np.array([0.5, 0.1, -0.1])

    expected = model.predict(params, exog_new, offset=offset, which=which)
    result = model.predict(
        params,
        exog_new.astype(nullable_dtype),
        offset=offset.astype(nullable_dtype),
        which=which,
    )
    assert type(result) is type(expected)
    assert result.dtype == expected.dtype
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("missing", ["drop", "none"])
@pytest.mark.parametrize("model_class", [OrdinalGEE, NominalGEE])
def test_multicategory_gee_exog(nullable_dtype, model_class, missing):
    rng = np.random.default_rng(12267)
    n = 60
    endog = pd.Series(rng.integers(0, 3, size=n).astype(float))
    exog = pd.DataFrame(
        rng.integers(0, 10, size=(n, 2)).astype(float), columns=["x1", "x2"]
    )
    exog.iloc[[3, 17], 0] = np.nan
    groups = np.repeat(np.arange(15), 4)

    if missing == "none":
        with pytest.raises(MissingDataError):
            model_class(endog, exog, groups, missing=missing)
        with pytest.raises(MissingDataError):
            model_class(endog, exog.astype(nullable_dtype), groups, missing=missing)
        return

    expected = model_class(endog, exog, groups, missing=missing).fit()
    result = model_class(
        endog, exog.astype(nullable_dtype), groups, missing=missing
    ).fit()
    assert_allclose(result.params, expected.params, rtol=1e-12)
    assert_allclose(result.bse, expected.bse, rtol=1e-12)
    assert_allclose(result.predict(), expected.predict(), rtol=1e-12)
