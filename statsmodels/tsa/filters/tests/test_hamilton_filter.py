"""Tests for the Hamilton (2018) regression-based trend-cycle filter.

References
----------
Hamilton, J. D. (2018). Why You Should Never Use the Hodrick-Prescott Filter.
Review of Economics and Statistics, 100(5), 831-843.
"""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.datasets import macrodata
from statsmodels.tsa.filters.filtertools import CycleTrendResult
from statsmodels.tsa.filters.hamilton_filter import hamilton_filter
from statsmodels.tsa.tests._contract import SERIES_FORMS, series_forms

# ---------------------------------------------------------------------------
# DGP helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(0)
_QUARTERLY = RNG.standard_normal(200)  # 200 quarters


# ---------------------------------------------------------------------------
# Output shapes and NaN locations
# ---------------------------------------------------------------------------


def test_output_shapes_default():
    rs = np.random.default_rng(238091)
    x = rs.standard_normal(50)
    res = hamilton_filter(x)
    cycle, trend = res.cycle, res.trend
    assert cycle.shape == (50,)
    assert trend.shape == (50,)


def test_returns_cycletrendresult():
    rs = np.random.default_rng(238091)
    x = rs.standard_normal(50)
    res = hamilton_filter(x)
    assert isinstance(res, CycleTrendResult)
    assert res[0] is res.cycle
    assert res[1] is res.trend


def test_output_shapes_custom_h_p():
    T = 80
    x = RNG.standard_normal(T)
    res = hamilton_filter(x, h=12, p=6)
    cycle, trend = res.cycle, res.trend
    assert cycle.shape == (T,)
    assert trend.shape == (T,)


def test_nan_prefix_default():
    """First p+h-1 = 4+8-1 = 11 values must be NaN (default h=8, p=4)."""
    res = hamilton_filter(_QUARTERLY)
    cycle, trend = res.cycle, res.trend
    assert np.all(np.isnan(cycle[:11]))
    assert np.all(np.isnan(trend[:11]))


def test_nan_prefix_custom():
    """First p+h-1 values NaN for custom h, p."""
    h, p = 3, 2
    T = 30
    x = RNG.standard_normal(T)
    res = hamilton_filter(x, h=h, p=p)
    cycle, trend = res.cycle, res.trend
    prefix = p + h - 1  # = 4
    assert np.all(np.isnan(cycle[:prefix]))
    assert np.all(np.isnan(trend[:prefix]))


def test_finite_after_nan_prefix():
    res = hamilton_filter(_QUARTERLY)
    cycle, trend = res.cycle, res.trend
    assert np.all(np.isfinite(cycle[11:]))
    assert np.all(np.isfinite(trend[11:]))


# ---------------------------------------------------------------------------
# Mathematical identities
# ---------------------------------------------------------------------------


def test_trend_plus_cycle_equals_x():
    """Trend + cycle must equal x wherever both are defined."""
    x = _QUARTERLY
    res = hamilton_filter(x)
    cycle, trend = res.cycle, res.trend
    assert_allclose(trend[11:] + cycle[11:], x[11:], atol=1e-10)


def test_trend_plus_cycle_equals_x_custom():
    h, p = 5, 3
    x = RNG.standard_normal(60)
    res = hamilton_filter(x, h=h, p=p)
    cycle, trend = res.cycle, res.trend
    start = p + h - 1
    assert_allclose(trend[start:] + cycle[start:], x[start:], atol=1e-10)


def test_cycle_mean_near_zero():
    """OLS residuals have mean zero (constant included in regressors)."""
    cycle = hamilton_filter(_QUARTERLY).cycle
    assert_allclose(np.nanmean(cycle), 0.0, atol=1e-10)


def test_n_finite_obs():
    """Number of finite observations equals T - p - h + 1."""
    T, h, p = 100, 8, 4
    x = RNG.standard_normal(T)
    cycle = hamilton_filter(x, h=h, p=p).cycle
    n_finite = np.sum(np.isfinite(cycle))
    assert n_finite == T - p - h + 1


# ---------------------------------------------------------------------------
# Correctness against direct OLS
# ---------------------------------------------------------------------------


def test_matches_direct_ols():
    """Hamilton filter should match explicit OLS regression."""
    x = _QUARTERLY
    h, p = 8, 4
    T = len(x)
    n_obs = T - p - h + 1

    Y = x[p + h - 1 :]
    cols = [x[p - 1 - j : T - h - j] for j in range(p)]
    cols.append(np.ones(n_obs))
    X = np.column_stack(cols)
    params, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    ols_cycle = Y - X @ params

    # hamilton_filter returns a CycleTrendResult(cycle, trend)
    ham_cycle = hamilton_filter(x, h=h, p=p).cycle
    assert_allclose(ham_cycle[p + h - 1 :], ols_cycle, atol=1e-10)


# ---------------------------------------------------------------------------
# Pandas integration
# ---------------------------------------------------------------------------


def test_pandas_series_input():
    s = pd.Series(_QUARTERLY, name="gdp")
    res = hamilton_filter(s)
    cycle, trend = res.cycle, res.trend
    assert isinstance(cycle, pd.Series)
    assert isinstance(trend, pd.Series)


def test_pandas_name_suffix():
    s = pd.Series(_QUARTERLY, name="gdp")
    res = hamilton_filter(s)
    cycle, trend = res.cycle, res.trend
    assert cycle.name == "gdp_cycle"
    assert trend.name == "gdp_trend"


def test_pandas_index_preserved():
    idx = pd.period_range("2000Q1", periods=len(_QUARTERLY), freq="Q").to_timestamp()
    s = pd.Series(_QUARTERLY, index=idx, name="gdp")
    cycle = hamilton_filter(s).cycle
    assert (cycle.index == idx).all()


def test_pandas_dataframe_column():
    df = pd.DataFrame({"gdp": _QUARTERLY, "cpi": _QUARTERLY * 0.5})
    cycle = hamilton_filter(df["gdp"]).cycle
    assert isinstance(cycle, pd.Series)


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------


def test_raises_h_zero():
    with pytest.raises(ValueError, match="h must be a positive integer"):
        hamilton_filter(_QUARTERLY, h=0)


def test_raises_p_zero():
    with pytest.raises(ValueError, match="p must be a positive integer"):
        hamilton_filter(_QUARTERLY, p=0)


def test_raises_too_short():
    with pytest.raises(ValueError, match="x must have at least 2p \\+ h"):
        hamilton_filter(np.ones(5), h=8, p=4)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("h", [3, 7])
@pytest.mark.parametrize("p", [2, 5, 7, 11])
def test_minimum_length_works(h, p):
    # There are p+1 regressors, so require at least p+1 observations
    # Requires at least 2 * p + h observations
    x = RNG.standard_normal(2 * p + h)
    cycle = hamilton_filter(x, h=h, p=p).cycle
    # Minimum number of non-nan values is the same as the number of regressors
    assert np.sum(np.isfinite(cycle)) == (p + 1), np.sum(np.isfinite(cycle))
    with pytest.raises(ValueError, match="x must have at least 2p \\+ h"):
        hamilton_filter(x[:-1], h=h, p=p)


# ---------------------------------------------------------------------------
# Monthly and annual recommended settings
# ---------------------------------------------------------------------------


def test_monthly_settings():
    """Monthly defaults: h=24, p=12 (two years ahead, one year lags)."""
    T = 120  # 10 years monthly
    x = RNG.standard_normal(T)
    cycle = hamilton_filter(x, h=24, p=12).cycle
    assert cycle.shape == (T,)
    start = 24 + 12 - 1  # = 35
    assert np.all(np.isnan(cycle[:start]))
    assert np.all(np.isfinite(cycle[start:]))


def test_annual_settings():
    """Annual example: h=2, p=4."""
    T = 50
    x = RNG.standard_normal(T)
    cycle = hamilton_filter(x, h=2, p=4).cycle
    start = 5
    assert np.all(np.isnan(cycle[:start]))
    assert np.all(np.isfinite(cycle[start:]))


# ---------------------------------------------------------------------------
# Integration with statsmodels filters API
# ---------------------------------------------------------------------------


def test_accessible_via_tsa_filters():
    from statsmodels.tsa.filters.hamilton_filter import hamilton_filter as hf

    assert callable(hf)


def test_importable_from_api():
    from statsmodels.tsa.filters.api import hamilton_filter as hf

    assert callable(hf)


# ---------------------------------------------------------------------------
# Stationarity property (I(1) input → stationary cycle)
# ---------------------------------------------------------------------------


def test_stationary_cycle_from_random_walk():
    """Hamilton filter produces stationary cycle from a random walk."""
    T = 500
    rs = np.random.RandomState(43894202)
    rw = np.cumsum(1 + rs.standard_normal(T))
    cycle = hamilton_filter(rw).cycle
    loc = ~np.isnan(cycle)
    c = cycle[loc]
    # Rough stationarity check: variance of first half ≈ variance of second half
    n = len(c) // 2
    ratio = (c[n:] ** 2).sum() / (c[:n] ** 2).sum()
    assert 0.3 < ratio < 3.0  # generous: just not trending wildly
    rw = rw[loc]
    ratio_rw = (rw[n:] ** 2).sum() / (rw[:n] ** 2).sum()
    assert not 0.3 < ratio_rw < 3.0  # generous: just not trending wildly


@pytest.mark.parametrize("use_pandas", [True, False])
def test_hamilton_filter_2d(use_pandas):
    T = 500
    rs = np.random.RandomState(43894202)
    rw_0 = np.cumsum(rs.standard_normal(T))
    rw_1 = np.cumsum(rs.standard_normal(T))
    rw_2d = np.column_stack([rw_0, rw_0, rw_1])
    if use_pandas:
        rw_2d = pd.DataFrame(rw_2d, columns=["Apple", "Banana", "Cherry"])
    res = hamilton_filter(rw_2d, 8, 4)
    cycle, trend = res.cycle, res.trend

    assert cycle.ndim == 2
    assert cycle.shape == (500, 3)
    assert trend.ndim == 2
    assert trend.shape == (500, 3)

    if use_pandas:
        assert isinstance(cycle, pd.DataFrame)
        assert list(cycle.columns) == ["Apple_cycle", "Banana_cycle", "Cherry_cycle"]
        assert isinstance(trend, pd.DataFrame)
        assert list(trend.columns) == ["Apple_trend", "Banana_trend", "Cherry_trend"]
        # Skip remainder of tests for pandas due to difference methods for indexing
        cycle = cycle.to_numpy()
        trend = trend.to_numpy()

    assert np.all(np.isnan(cycle[:11, :]))
    assert np.all(np.isfinite(cycle[11:, :]))
    assert np.all(np.isnan(trend[:11, :]))
    assert np.all(np.isfinite(trend[11:, :]))
    assert_allclose(cycle[:, 0], cycle[:, 1])
    assert_allclose(trend[:, 0], trend[:, 1])
    assert not np.allclose(cycle[:, 0], cycle[:, 2])
    assert not np.allclose(trend[:, 0], trend[:, 2])


@pytest.mark.parametrize("form", SERIES_FORMS + ("int",))
def test_hamilton_filter_input_forms(form):
    # x is documented as array_like: every form of a 1-d series gives the
    # values of the ndarray, and pandas input keeps its index
    x = _QUARTERLY[:80].cumsum()
    forms = series_forms(x)
    forms["int"] = np.round(10 * x).astype(np.int64)
    x_form = forms[form]
    res = hamilton_filter(x_form, h=8, p=4)
    expected = hamilton_filter(np.asarray(x_form, dtype=float).squeeze(), h=8, p=4)
    for actual, desired in zip(res, expected, strict=True):
        assert_allclose(np.asarray(actual).squeeze(), desired, rtol=1e-10)
        if isinstance(x_form, (pd.Series, pd.DataFrame)):
            assert type(actual) is type(x_form)
            pd.testing.assert_index_equal(actual.index, x_form.index)
        else:
            assert isinstance(actual, np.ndarray)
            assert actual.ndim == np.ndim(x_form)


@pytest.mark.parametrize("h, p", [(8, 4), (4, 2), (12, 6)])
def test_hamilton_filter_r_reference(h, p):
    # neverhpfilter::yth_filter, written by generate_results_stattools.R in
    # tsa/tests/results
    results = Path(__file__).parents[2] / "tests" / "results"
    frame = pd.read_csv(results / "results_stattools_r.csv")
    frame = frame[(frame["func"] == "hamilton") & (frame["case"] == f"{h}|{p}")]
    x = 100 * np.log(macrodata.load_pandas().data["realgdp"][:80])
    res = hamilton_filter(x, h=h, p=p)
    for name in ("trend", "cycle"):
        expected = frame.loc[frame["name"] == name, "value"]
        # atol: cycle is a difference of values near 800
        assert_allclose(getattr(res, name), expected, rtol=1e-10, atol=1e-9)
