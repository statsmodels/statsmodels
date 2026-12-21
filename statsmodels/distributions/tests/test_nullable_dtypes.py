"""
pandas data with nullable dtypes in copulas and empirical distributions

The pandas dtypes that hold missing values as ``pd.NA``, such as ``Float64``,
``Int64`` and the pyarrow dtypes, give the results of the float64 data with
NaN in the same places (GH#12267).
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

from statsmodels.distributions.bernstein import (
    BernsteinDistribution,
    BernsteinDistributionBV,
)
from statsmodels.distributions.copula.api import (
    ClaytonCopula,
    CopulaDistribution,
    ExtremeValueCopula,
    FrankCopula,
    GaussianCopula,
    GumbelCopula,
    StudentTCopula,
)
from statsmodels.distributions.copula.depfunc_ev import HR
from statsmodels.distributions.empirical_distribution import ECDF

NOBS = 30


def _data(low=0, high=10):
    rng = np.random.default_rng(12267)
    data = pd.DataFrame(
        rng.integers(low, high, size=(NOBS, 2)).astype(float), columns=["a", "b"]
    )
    data.iloc[[3, 8], 0] = np.nan
    data.iloc[5, 1] = np.nan
    return data


def _unit_interval_data(nullable_dtype):
    # points in (0, 1), which integer dtypes cannot hold
    if pd.api.types.is_integer_dtype(pd.api.types.pandas_dtype(nullable_dtype)):
        pytest.skip("integer dtypes cannot hold points in (0, 1)")
    return _data(1, 16) / 16


COPULAS = {
    "Clayton": ClaytonCopula(theta=2.0),
    "Frank": FrankCopula(theta=2.0),
    "Gumbel": GumbelCopula(theta=2.0),
    "Gaussian": GaussianCopula(corr=0.5),
    "StudentT": StudentTCopula(corr=0.5, df=5),
    "ExtremeValue": ExtremeValueCopula(transform=HR(), args=(2.0,)),
}
COPULA_METHODS = [
    (copula, method)
    for copula in COPULAS
    for method in ["cdf", "pdf", "logpdf"]
    # the cdf of the t copula is not available
    if (copula, method) != ("StudentT", "cdf")
]


@pytest.mark.parametrize("copula, method", COPULA_METHODS)
def test_copula(nullable_dtype, copula, method):
    u = _unit_interval_data(nullable_dtype)
    func = getattr(COPULAS[copula], method)
    kwargs = {"rng": 0} if (copula, method) == ("Gaussian", "cdf") else {}
    expected = func(u, **kwargs)
    result = func(u.astype(nullable_dtype), **kwargs)
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("copula", ["Clayton", "Gumbel", "Gaussian", "StudentT"])
def test_copula_fit_corr_param(nullable_dtype, copula):
    data = _data()
    expected = COPULAS[copula].fit_corr_param(data)
    result = COPULAS[copula].fit_corr_param(data.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)


def test_copula_fit_corr_param_raises(nullable_dtype):
    data = _data()
    with pytest.raises(ValueError, match="not finite"):
        FrankCopula().fit_corr_param(data)
    with pytest.raises(ValueError, match="not finite"):
        FrankCopula().fit_corr_param(data.astype(nullable_dtype))


@pytest.mark.parametrize("method", ["cdf", "pdf", "logpdf"])
def test_copula_distribution(nullable_dtype, method):
    data = _data(0, 4)
    dist = CopulaDistribution(ClaytonCopula(theta=2.0), [stats.norm, stats.norm])
    expected = getattr(dist, method)(data)
    result = getattr(dist, method)(data.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)


def test_ecdf(nullable_dtype):
    rng = np.random.default_rng(12267)
    ecdf = ECDF(rng.integers(0, 10, size=NOBS).astype(float))
    data = _data()
    expected = ecdf(data)
    result = ecdf(data.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)


BERNSTEIN = {
    "BernsteinDistribution": BernsteinDistribution,
    "BernsteinDistributionBV": BernsteinDistributionBV,
}


@pytest.mark.parametrize("method", ["cdf", "pdf"])
@pytest.mark.parametrize("distribution", list(BERNSTEIN))
def test_bernstein(nullable_dtype, distribution, method):
    x = _unit_interval_data(nullable_dtype)
    cdf_grid = BernsteinDistribution.from_data(x.dropna().to_numpy(), 4).cdf_grid
    dist = BERNSTEIN[distribution](cdf_grid)
    expected = getattr(dist, method)(x)
    result = getattr(dist, method)(x.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)
