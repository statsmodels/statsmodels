import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from statsmodels.datasets import nile


@pytest.mark.parametrize("loader", [nile.load, nile.load_pandas])
def test_nile_endog(loader):
    ds = loader()
    endog = ds.endog
    assert endog.name == "volume"
    assert endog.index.name == "year"
    assert endog.index.dtype.kind == "i"
    assert_array_equal(endog.index, np.arange(1871, 1971))
    assert_allclose(endog, ds.data["volume"], rtol=1e-12)
    # R: datasets::Nile; sum(Nile), sum(seq_along(Nile) * Nile)
    position = np.arange(1, 101)
    assert_allclose(endog.sum(), 91935, rtol=1e-12)
    assert_allclose((position * endog).sum(), 4416548, rtol=1e-12)
    assert_allclose(endog.loc[[1871, 1898, 1899, 1970]], [1120, 1100, 774, 740], rtol=1e-12)
