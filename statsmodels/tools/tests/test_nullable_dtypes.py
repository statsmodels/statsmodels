"""
Tests of pandas data with nullable dtypes in the tools functions

Columns with a nullable dtype, such as ``Float64``, ``Int64`` or a pyarrow
dtype, hold missing values as ``pd.NA``. Such data must give the results of
the float64 data with NaN in the same places, see issue #12267.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.tools.tools import recipr, recipr0


@pytest.mark.parametrize("func", [recipr, recipr0])
def test_recipr(nullable_dtype, func):
    rng = np.random.default_rng(12267)
    # zeros, positive values and missing values
    x = pd.DataFrame(rng.integers(0, 5, size=(20, 2)).astype(float), columns=["a", "b"])
    x.iloc[3, 0] = np.nan
    x.iloc[11, 1] = np.nan
    expected = func(x)
    result = func(x.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)
