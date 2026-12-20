"""
Nonparametric estimators with pandas data of nullable dtypes, issue #12267

pandas dtypes that hold missing values as ``pd.NA`` (``Float64``, ``Int64``,
the pyarrow dtypes, ...) give the results of float64 data with NaN in the
same places. A DataFrame with two or more such columns is an object array
for ``np.asarray``, also without missing values.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.nonparametric.kernel_density import (
    KDEMultivariate,
    KDEMultivariateConditional,
)
from statsmodels.nonparametric.kernel_regression import KernelCensoredReg, KernelReg


def _frame(nobs, seed, missing=()):
    # a continuous variable and an unordered discrete variable with small
    # non-negative integers stored as float64, which every nullable dtype
    # holds exactly, with nan at the (row, column) positions in missing
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        {
            "c": rng.integers(0, 10, size=nobs).astype(float),
            "u": rng.integers(0, 3, size=nobs).astype(float),
        }
    )
    for row, col in missing:
        data.iloc[row, col] = np.nan
    return data


DATA = _frame(30, 0)
ENDOG = pd.Series(
    np.random.default_rng(1).integers(0, 10, size=30).astype(float), name="y"
)
BW = [2.0, 0.3]
# nan in the continuous variable gives a nan estimate, nan in the discrete
# variable a level that differs from every observed level. The local linear
# regression is not defined at nan in a continuous variable and the cdf not at
# nan in a discrete variable, so their points have nan only in the other one.
POINTS = _frame(6, 2, missing=[(1, 0), (4, 1)])
POINTS_C = _frame(6, 2, missing=[(1, 0), (4, 0)])
POINTS_U = _frame(6, 2, missing=[(1, 1), (4, 1)])

EVALUATE = {
    "KDEMultivariate.pdf": lambda c: KDEMultivariate(c(DATA), "cu", bw=BW).pdf(
        c(POINTS)
    ),
    "KDEMultivariate.cdf": lambda c: KDEMultivariate(c(DATA), "cu", bw=BW).cdf(
        c(POINTS_C)
    ),
    "KDEMultivariateConditional.pdf": lambda c: KDEMultivariateConditional(
        c(ENDOG), c(DATA), "c", "cu", bw=[2.0] + BW
    ).pdf(c(POINTS["c"]), c(POINTS)),
    "KDEMultivariateConditional.cdf": lambda c: KDEMultivariateConditional(
        c(ENDOG), c(DATA), "c", "cu", bw=[2.0] + BW
    ).cdf(c(POINTS_C["c"]), c(POINTS_C)),
    "KernelReg.fit": lambda c: np.column_stack(
        KernelReg(c(ENDOG), c(DATA), "cu", bw=BW).fit(c(POINTS_U))
    ),
    "KernelCensoredReg.fit": lambda c: np.column_stack(
        KernelCensoredReg(c(ENDOG), c(DATA), "cu", "ll", bw=BW).fit(c(POINTS_U))
    ),
}


@pytest.mark.parametrize("method", list(EVALUATE))
def test_evaluation_points(nullable_dtype, method):
    call = EVALUATE[method]
    expected = call(lambda data: data)
    assert np.isnan(expected).any()
    result = call(lambda data: data.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)
