import numpy as np
from numpy.testing import assert_equal
import pandas as pd
import pytest
from scipy import linalg

from statsmodels.tools.catadd import add_indep


def _candidates():
    x1 = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    x2 = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    x0 = np.ones(len(x2))
    x = np.column_stack([x0, x1[:, None] * np.arange(3), x2[:, None] * np.arange(2)])
    varnames = (
        ["const"]
        + [f"var1_{i:d}" for i in np.arange(3)]
        + [f"var2_{i:d}" for i in np.arange(2)]
    )
    return x, varnames, np.column_stack((x0, x1, x2))


@pytest.mark.filterwarnings("ignore:add_indep is deprecated:FutureWarning")
@pytest.mark.parametrize(
    "convert",
    [
        lambda x: x,
        lambda x: list(x.T),
        lambda x: tuple(x.T),
        pd.DataFrame,
        lambda x: pd.DataFrame(x, columns=list("abcdef")),
    ],
    ids=["ndarray", "list", "tuple", "DataFrame", "DataFrame_labels"],
)
def test_add_indep(convert):
    # A DataFrame has the variables in columns, as a 2-d ndarray
    x, varnames, expected = _candidates()
    xo, vo = add_indep(convert(x), varnames)

    assert_equal(xo, expected)
    assert_equal((linalg.svdvals(x) > 1e-12).sum(), 3)
    assert_equal(vo, ["const", "var1_1", "var2_1"])


@pytest.mark.filterwarnings("ignore:add_indep is deprecated:FutureWarning")
@pytest.mark.parametrize("dtype", [None, np.float64])
def test_add_indep_dtype(dtype):
    # Without dtype the output has the dtype of the first column
    x, varnames, expected = _candidates()
    columns = [col.astype(np.int64) for col in x.T]
    xo, vo = add_indep(columns, varnames, dtype=dtype)
    assert xo.dtype == (np.int64 if dtype is None else np.float64)
    assert_equal(xo, expected)
    assert_equal(vo, ["const", "var1_1", "var2_1"])


def test_add_indep_deprecated():
    x, varnames, expected = _candidates()
    with pytest.warns(FutureWarning, match="add_indep is deprecated") as record:
        xo, vo = add_indep(x, varnames)
    # the warning points at the caller
    assert record[0].filename == __file__
    assert_equal(xo, expected)
    assert_equal(vo, ["const", "var1_1", "var2_1"])
