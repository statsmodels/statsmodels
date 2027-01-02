"""
Plots of pandas data with nullable dtypes

The pandas dtypes that hold missing values as ``pd.NA`` (``Float64``,
``Int64``, ... and the pyarrow dtypes) give the plot of the same data as
float64 with NaN, see GH 12267.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.graphics.dotplots import dot_plot
from statsmodels.graphics.functional import fboxplot, hdrboxplot, rainbowplot
from statsmodels.graphics.plot_grids import scatter_ellipse
from statsmodels.graphics.regressionplots import ceres_resids, plot_ceres_residuals
from statsmodels.graphics.tsaplots import month_plot, quarter_plot
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.sm_exceptions import MissingDataError
from statsmodels.tools.tools import add_constant

pytestmark = [
    pytest.mark.matplotlib,
    pytest.mark.thread_unsafe(reason="Uses matplotlib"),
]


def _ints(seed, size):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 10, size=size).astype(float)


def _plotted(fig):
    # the data coordinates of the lines, collections and patches
    coords = []
    for ax in fig.axes:
        coords += [line.get_xydata() for line in ax.lines]
        for coll in ax.collections:
            coords.append(coll.get_offsets())
            coords += [path.vertices for path in coll.get_paths()]
        for patch in ax.patches:
            vertices = patch.get_path().vertices
            coords.append(patch.get_patch_transform().transform(vertices))
    return [np.asarray(c, dtype=float) for c in coords]


def _assert_same_plot(result, expected, nullable_dtype):
    # a Float32 Series stays single precision
    rtol = 1e-5 if nullable_dtype == "Float32" else 1e-12
    result, expected = _plotted(result), _plotted(expected)
    assert len(result) == len(expected)
    for res, exp in zip(result, expected, strict=True):
        assert_allclose(res, exp, rtol=rtol)


@pytest.mark.parametrize("func", [fboxplot, rainbowplot])
def test_functional_boxplots(close_figures, nullable_dtype, func):
    data = pd.DataFrame(_ints(0, (20, 6)))
    data.iloc[[2, 7], [1, 4]] = np.nan
    kwargs = {"factor": 1.5} if func is fboxplot else {}
    expected = func(data, **kwargs)
    result = func(data.astype(nullable_dtype), **kwargs)
    if func is fboxplot:
        for res, exp in zip(result[1:], expected[1:], strict=True):
            assert_allclose(res, exp, rtol=1e-12)
        result, expected = result[0], expected[0]
    _assert_same_plot(result, expected, nullable_dtype)


def test_hdrboxplot(close_figures, nullable_dtype):
    data = pd.DataFrame(_ints(1, (20, 6)))
    kwargs = {"ncomp": 1, "bw": [1.0], "use_brute": True, "n_jobs": 1}
    fig, expected = hdrboxplot(data, **kwargs)
    result_fig, result = hdrboxplot(data.astype(nullable_dtype), **kwargs)
    for attr in ("median", "hdr_50", "hdr_90", "outliers", "outliers_idx"):
        assert_allclose(getattr(result, attr), getattr(expected, attr), rtol=1e-12)
    _assert_same_plot(result_fig, fig, nullable_dtype)

    # NA raises as NaN does
    data.iloc[3, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        hdrboxplot(data, **kwargs)
    with pytest.raises(ValueError, match="non-finite"):
        hdrboxplot(data.astype(nullable_dtype), **kwargs)


def test_scatter_ellipse(close_figures, nullable_dtype):
    data = pd.DataFrame(_ints(2, (30, 3)), columns=["a", "b", "c"])
    expected = scatter_ellipse(data)
    result = scatter_ellipse(data.astype(nullable_dtype))
    _assert_same_plot(result, expected, nullable_dtype)


def test_ceres_resids_cond_means(close_figures, nullable_dtype):
    exog = pd.DataFrame(_ints(3, (50, 2)), columns=["x1", "x2"])
    endog = exog["x1"] + 0.5 * exog["x2"] + _ints(4, 50)
    res = OLS(endog, add_constant(exog)).fit()
    cond_means = pd.DataFrame(_ints(5, (50, 2)))

    expected = ceres_resids(res, "x1", cond_means=cond_means)
    result = ceres_resids(res, "x1", cond_means=cond_means.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)
    expected = plot_ceres_residuals(res, "x1", cond_means=cond_means)
    result = plot_ceres_residuals(
        res, "x1", cond_means=cond_means.astype(nullable_dtype)
    )
    _assert_same_plot(result, expected, nullable_dtype)

    # NA raises as NaN does
    cond_means.iloc[3, 1] = np.nan
    with pytest.raises(MissingDataError):
        ceres_resids(res, "x1", cond_means=cond_means)
    with pytest.raises(MissingDataError):
        ceres_resids(res, "x1", cond_means=cond_means.astype(nullable_dtype))


def test_dot_plot_intervals(close_figures, nullable_dtype):
    points = pd.Series(_ints(6, 10))
    intervals = pd.DataFrame(_ints(7, (10, 2)))
    intervals.iloc[4, 1] = np.nan
    expected = dot_plot(points, intervals=intervals)
    result = dot_plot(
        points.astype(nullable_dtype), intervals=intervals.astype(nullable_dtype)
    )
    _assert_same_plot(result, expected, nullable_dtype)


@pytest.mark.parametrize("func, freq", [(month_plot, "M"), (quarter_plot, "Q")])
def test_seasonal_plots(close_figures, nullable_dtype, func, freq):
    index = pd.period_range("2000-01", periods=36, freq=freq)
    x = pd.Series(_ints(8, 36), index=index)
    x.iloc[[5, 14]] = np.nan
    expected = func(x)
    result = func(x.astype(nullable_dtype))
    _assert_same_plot(result, expected, nullable_dtype)
