from statsmodels.compat.python import PYTHON_IMPL_WASM

import ast
from concurrent.futures.process import BrokenProcessPool
from itertools import combinations
import os
from pathlib import Path
import pickle
import re
import sys
import types
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

from statsmodels.datasets import elnino
from statsmodels.graphics import functional
from statsmodels.graphics.functional import (
    banddepth,
    fboxplot,
    hdrboxplot,
    rainbowplot,
)
from statsmodels.multivariate.pca import PCA
from statsmodels.nonparametric.kernel_density import KDEMultivariate
from statsmodels.tools.testing import warns_or_none

try:
    import matplotlib as mpl
    from matplotlib.colors import to_rgba
    import matplotlib.pyplot as plt
except ImportError:
    pass


# Reference values from R, see generate_results_functional.R in this directory
RESULTS_DIR = Path(__file__).parent / "results"

data = elnino.load()
data.raw_data = np.asarray(data.raw_data)
labels = data.raw_data[:, 0].astype(int)
data = data.raw_data[:, 1:]

# GH 3790: the normal reference bandwidths of the principal component scores
# of the data change after statsmodels 0.18, test_hdr_normal_reference_warning
# tests the warning
pytestmark = pytest.mark.filterwarnings(
    "ignore:The normal reference bandwidths of hdrboxplot:FutureWarning"
)


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Matplotlib uses different backend in WASM"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_basic(close_figures):
    # The worker pool forks, which warns when the process is threaded (platform dependent)
    with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
        _, hdr = hdrboxplot(
            data, labels=labels, rng=12345, kernel_rng=1234567
        )

    assert len(hdr.extra_quantiles) == 0

    median_t = [
        24.247,
        25.625,
        25.964,
        24.999,
        23.648,
        22.302,
        21.231,
        20.366,
        20.168,
        20.434,
        21.111,
        22.299,
    ]

    assert_almost_equal(hdr.median, median_t, decimal=2)

    quant = np.vstack([hdr.outliers, hdr.hdr_90, hdr.hdr_50])
    quant_t = np.vstack(
        [
            [
                24.36,
                25.42,
                25.40,
                24.96,
                24.21,
                23.35,
                22.50,
                21.89,
                22.04,
                22.88,
                24.57,
                25.89,
            ],
            [
                27.25,
                28.23,
                28.85,
                28.82,
                28.37,
                27.43,
                25.73,
                23.88,
                22.26,
                22.22,
                22.21,
                23.19,
            ],
            [
                23.70,
                26.08,
                27.17,
                26.74,
                26.77,
                26.15,
                25.59,
                24.95,
                24.69,
                24.64,
                25.85,
                27.08,
            ],
            [
                28.12,
                28.82,
                29.24,
                28.45,
                27.36,
                25.19,
                23.61,
                22.27,
                21.31,
                21.37,
                21.60,
                22.81,
            ],
            [
                25.48,
                26.99,
                27.51,
                27.04,
                26.23,
                24.94,
                23.69,
                22.72,
                22.26,
                22.64,
                23.33,
                24.44,
            ],
            [
                23.11,
                24.50,
                24.66,
                23.44,
                21.74,
                20.58,
                19.68,
                18.84,
                18.76,
                18.99,
                19.66,
                20.86,
            ],
            [
                24.84,
                26.23,
                26.67,
                25.93,
                24.87,
                23.57,
                22.46,
                21.45,
                21.26,
                21.57,
                22.14,
                23.41,
            ],
            [
                23.62,
                25.10,
                25.34,
                24.22,
                22.74,
                21.52,
                20.40,
                19.56,
                19.63,
                19.67,
                20.37,
                21.76,
            ],
        ]
    )

    assert_almost_equal(quant, quant_t, decimal=0)

    labels_pos = np.all(np.isin(data, hdr.outliers).reshape(data.shape), axis=1)
    outliers = labels[labels_pos]
    assert_equal([1982, 1983, 1997, 1998], outliers)
    assert_equal(labels[hdr.outliers_idx], outliers)


@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_basic_brute(close_figures):
    # The worker pool forks, which warns when the process is threaded (platform dependent)
    with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
        _, hdr = hdrboxplot(
            data, ncomp=2, labels=labels, use_brute=True, kernel_rng=1234567
        )
    assert len(hdr.extra_quantiles) == 0
    median_t = [
        24.247,
        25.625,
        25.964,
        24.999,
        23.648,
        22.302,
        21.231,
        20.366,
        20.168,
        20.434,
        21.111,
        22.299,
    ]

    assert_almost_equal(hdr.median, median_t, decimal=2)


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_plot(close_figures):
    fig = plt.figure()
    ax = fig.add_subplot(111)

    # The worker pool forks, which warns when the process is threaded (platform dependent)
    with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
        hdrboxplot(
            data,
            labels=labels.tolist(),
            ax=ax,
            threshold=1,
            rng=12345,
            kernel_rng=1234567,
        )

    ax.set_xlabel("Month of the year")
    ax.set_ylabel("Sea surface temperature (C)")
    ax.set_xticks(np.arange(13, step=3) - 1)
    ax.set_xticklabels(["", "Mar", "Jun", "Sep", "Dec"])
    ax.set_xlim([-0.2, 11.2])


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_alpha(close_figures):
    alpha = [0.7]
    # The worker pool forks, which warns when the process is threaded (platform dependent)
    with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
        _, hdr = hdrboxplot(data, alpha=alpha, rng=12345, kernel_rng=1234567)

    assert alpha == [0.7]
    extra_quant_t = np.vstack(
        [
            [
                25.1,
                26.5,
                27.0,
                26.4,
                25.4,
                24.1,
                23.0,
                22.0,
                21.7,
                22.1,
                22.7,
                23.8,
            ],
            [
                23.4,
                24.8,
                25.0,
                23.9,
                22.4,
                21.1,
                20.0,
                19.3,
                19.2,
                19.4,
                20.1,
                21.3,
            ],
        ]
    )
    assert_almost_equal(hdr.extra_quantiles, extra_quant_t, decimal=0)


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_multiple_alpha(close_figures):
    # The worker pool forks, which warns when the process is threaded (platform dependent)
    with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
        _, hdr = hdrboxplot(
            data, alpha=[0.4, 0.92], rng=12345, kernel_rng=1234567
        )

    extra_quant_t = [
        [
            25.712,
            27.052,
            27.711,
            27.200,
            26.162,
            24.833,
            23.639,
            22.378,
            22.250,
            22.640,
            23.472,
            24.649,
        ],
        [
            22.973,
            24.526,
            24.608,
            23.343,
            21.908,
            20.655,
            19.750,
            19.046,
            18.812,
            18.989,
            19.520,
            20.685,
        ],
        [
            24.667,
            26.033,
            26.416,
            25.584,
            24.308,
            22.849,
            21.684,
            20.948,
            20.483,
            21.019,
            21.751,
            22.890,
        ],
        [
            23.873,
            25.371,
            25.667,
            24.644,
            23.177,
            21.923,
            20.791,
            20.015,
            19.697,
            19.951,
            20.622,
            21.858,
        ],
    ]
    assert_almost_equal(hdr.extra_quantiles, np.vstack(extra_quant_t), decimal=0)


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("make_alpha", [list, tuple, np.array])
def test_hdr_alpha_reused(close_figures, make_alpha):
    # A reused alpha must not collect the levels of an earlier call, here the
    # threshold of the first call: the second call returns the extra quantiles
    # of a call with a fresh alpha.
    alpha = make_alpha([0.8])
    kwargs = {"rng": 12345, "kernel_rng": 1234567}
    # The worker pool forks, which warns when the process is threaded (platform dependent)
    with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
        hdrboxplot(data, alpha=alpha, threshold=0.93, **kwargs)
    with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
        _, reused = hdrboxplot(data, alpha=alpha, threshold=0.95, **kwargs)
    with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
        _, fresh = hdrboxplot(data, alpha=[0.8], threshold=0.95, **kwargs)

    assert list(alpha) == [0.8]
    assert np.shape(reused.extra_quantiles) == np.shape(fresh.extra_quantiles)
    assert_allclose(reused.extra_quantiles, fresh.extra_quantiles)
    assert_equal(reused.outliers_idx, fresh.outliers_idx)


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_threshold(close_figures):
    alpha = [0.8]
    # The worker pool forks, which warns when the process is threaded (platform dependent)
    with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
        _, hdr = hdrboxplot(
            data, alpha=alpha, threshold=0.93, rng=12345, kernel_rng=1234567
        )
    assert alpha == [0.8]
    labels_pos = np.all(np.isin(data, hdr.outliers).reshape(data.shape), axis=1)
    outliers = labels[labels_pos]
    assert_equal([1968, 1982, 1983, 1997, 1998], outliers)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "make_data, expected_labels",
    [
        (list, ["4", "33", "47", "48"]),
        (lambda x: [list(row) for row in x], ["4", "33", "47", "48"]),
        # a DataFrame labels the curves with its index
        (lambda x: pd.DataFrame(x, index=labels), ["1954", "1983", "1997", "1998"]),
    ],
    ids=["list-of-arrays", "list-of-lists", "DataFrame"],
)
def test_hdr_data_sequence(close_figures, make_data, expected_labels):
    # The documented data are a sequence of curves. A list has an ``index``
    # method, which was taken for the labels of a DataFrame.
    # One component and the brute force optimizer in this process: fast, and
    # the outliers are the same four curves as for the array.
    kwargs = {"ncomp": 1, "use_brute": True, "n_jobs": 1, "kernel_rng": 1234567}
    fig, ax = plt.subplots()
    _, hdr = hdrboxplot(make_data(data), ax=ax, **kwargs)
    _, expected = hdrboxplot(data, **kwargs)
    assert_equal(hdr.outliers_idx, [4, 33, 47, 48])
    assert_equal(hdr.outliers, data[[4, 33, 47, 48]])
    assert_allclose(hdr.median, expected.median, rtol=1e-12)
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == expected_labels


@pytest.mark.slow
@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_bw(close_figures):
    # The worker pool forks, which warns when the process is threaded (platform dependent)
    with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
        _, hdr = hdrboxplot(data, bw="cv_ml", rng=12345, kernel_rng=1234567)

    median_t = [
        24.25,
        25.64,
        25.99,
        25.04,
        23.71,
        22.38,
        21.31,
        20.44,
        20.24,
        20.51,
        21.19,
        22.38,
    ]
    assert_almost_equal(hdr.median, median_t, decimal=2)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_normal_reference_warning(close_figures):
    # GH 3790: the warning points at the caller of hdrboxplot and gives the
    # current bandwidths, which silence it and give the same result
    kwargs = {"rng": 12345, "kernel_rng": 1234567, "n_jobs": 1}
    with pytest.warns(FutureWarning, match="bandwidths of hdrboxplot") as rec:
        _, hdr = hdrboxplot(data[:, :4], **kwargs)
    assert len(rec) == 1
    assert rec[0].filename == __file__
    bw = ast.literal_eval(re.search(r"bw=(\[.*?\])", str(rec[0].message)).group(1))
    assert len(bw) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _, explicit = hdrboxplot(data[:, :4], bw=bw, **kwargs)
    assert_allclose(explicit.median, hdr.median, rtol=1e-12)
    assert_allclose(explicit.hdr_50, hdr.hdr_50, rtol=1e-12)


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_ncomp(close_figures):
    # The worker pool forks, which warns when the process is threaded (platform dependent)
    with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
        _, hdr = hdrboxplot(data, ncomp=3, rng=12345, kernel_rng=1234567)
    median_t = [
        24.33,
        25.71,
        26.04,
        25.08,
        23.74,
        22.40,
        21.32,
        20.45,
        20.25,
        20.53,
        21.20,
        22.39,
    ]
    assert_almost_equal(hdr.median, median_t, decimal=2)


def _fill_between_data(collection, npts):
    # fill_between draws one polygon: the start point, y1 forward, the last
    # point of y2, y2 backward, and the closing point
    vertices = collection.get_paths()[0].vertices
    assert len(vertices) == 2 * npts + 3
    x = vertices[1 : npts + 1, 0]
    y1 = vertices[1 : npts + 1, 1]
    y2 = vertices[npts + 2 : 2 * npts + 2][::-1, 1]
    return x, y1, y2


def _hdr_one_component_by_grid(curves, kernel_rng):
    """
    HDR boxplot quantities for one PCA component, from a fine grid

    With one component, the curves are a line in the factor, so the
    curve at any factor value is known exactly, and the extreme curves of a
    density band are the extremes over a fine grid of factor values.
    """
    pca = PCA(curves, ncomp=1)
    factors = pca.factors
    # curve(f) = intercept + f * slope, exactly
    slope, intercept = np.polyfit(factors[:, 0], pca.project(), 1)
    # the normal reference bandwidth of the factor changes after statsmodels
    # 0.18 (GH 3790), as the one of hdrboxplot
    with pytest.warns(FutureWarning, match="normal reference bandwidths of this"):
        kde = KDEMultivariate(factors, var_type="c", rng=kernel_rng)
    pdf = kde.pdf(factors)

    def level(coverage):
        return np.percentile(pdf, (1 - coverage) * 100, method="midpoint")

    grid = np.linspace(factors.min(), factors.max(), 20001)
    grid_pdf = kde.pdf(grid[:, None])

    def extremes(low, high):
        inside = (grid_pdf > low) & (grid_pdf < high)
        band = intercept + np.outer(grid[inside], slope)
        return band.max(axis=0), band.min(axis=0)

    out = {
        "outliers_idx": np.flatnonzero(pdf < level(0.95)),
        "median": intercept + grid[np.argmax(grid_pdf)] * slope,
        "hdr_50": extremes(level(0.5), np.inf),
        "hdr_90": extremes(level(0.9), level(0.5)),
        # largest change of a curve between two points of the optimizer's grid
        "brute_step": np.ptp(factors) / 19 * np.abs(slope),
        "grid_step": np.ptp(factors) / 20000 * np.abs(slope),
    }
    return out


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_brute_one_process(close_figures):
    # use_brute with n_jobs=1 computes the band curves without a worker
    # process. With one component, the curves are known on a fine grid.
    fig, hdr = hdrboxplot(
        data, ncomp=1, use_brute=True, labels=labels, n_jobs=1, kernel_rng=1234567
    )
    expected = _hdr_one_component_by_grid(data, kernel_rng=1234567)
    assert_equal(hdr.outliers_idx, expected["outliers_idx"])
    assert_equal(hdr.outliers, data[expected["outliers_idx"]])
    assert len(expected["outliers_idx"]) == 4

    # The density at the median is the largest, so does not change to first
    # order with the factor: the optimizer stops within the grid step
    assert_allclose(hdr.median, expected["median"], atol=0.1)

    # The optimizer starts from a grid of 20 factor values, and cannot leave
    # the density band, so it stops between the true extreme and the extreme
    # of the grid.
    for name in ("hdr_50", "hdr_90"):
        sup, inf = (np.asarray(curve) for curve in getattr(hdr, name))
        true_sup, true_inf = expected[name]
        slack = expected["brute_step"] + 2 * expected["grid_step"]
        assert np.all(sup <= true_sup + 2 * expected["grid_step"])
        assert np.all(sup >= true_sup - slack)
        assert np.all(inf >= true_inf - 2 * expected["grid_step"])
        assert np.all(inf <= true_inf + slack)
        assert np.all(sup > inf)
    # the 90% band contains the 50% band, which contains the median
    assert np.all(np.asarray(hdr.hdr_90[0]) >= np.asarray(hdr.hdr_50[0]))
    assert np.all(np.asarray(hdr.hdr_90[1]) <= np.asarray(hdr.hdr_50[1]))
    assert np.all(np.asarray(hdr.hdr_50[0]) >= hdr.median)
    assert np.all(np.asarray(hdr.hdr_50[1]) <= hdr.median)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("as_frame", [False, True])
@pytest.mark.parametrize("given_xdata", [False, True])
def test_hdr_plot_data(close_figures, as_frame, given_xdata):
    # Everything the plot shows, read back from the artists. The labels of a
    # DataFrame are its index, those of an array its positions. Without xdata,
    # the curves are drawn against 0, 1, ...
    if given_xdata:
        xdata = 3.0 + 2.0 * np.arange(data.shape[1])
    else:
        xdata = np.arange(data.shape[1])
    index = labels
    if as_frame:
        curves = pd.DataFrame(data, index=index)
        expected_labels = index
    else:
        curves = data
        expected_labels = np.arange(len(data))
    fig, ax = plt.subplots()
    _, hdr = hdrboxplot(
        curves,
        ncomp=1,
        use_brute=True,
        xdata=xdata if given_xdata else None,
        n_jobs=1,
        kernel_rng=1234567,
        ax=ax,
    )
    out_idx = hdr.outliers_idx
    assert_equal(out_idx, [4, 33, 47, 48])
    out_labels = [str(expected_labels[i]) for i in out_idx]

    nobs, npts = data.shape
    lines = ax.lines
    # one line per curve, then the median, then one line per outlier
    for i in range(nobs):
        assert_allclose(lines[i].get_xydata()[:, 0], xdata)
        assert_equal(lines[i].get_xydata()[:, 1], data[i])
    median = lines[nobs]
    assert median.get_label() == "Median"
    assert to_rgba(median.get_color()) == to_rgba("k")
    assert_allclose(median.get_xydata()[:, 0], xdata)
    assert_equal(median.get_xydata()[:, 1], hdr.median)
    assert len(lines) == nobs + 1 + len(out_idx)
    for line, i, text in zip(lines[nobs + 1 :], out_idx, out_labels, strict=True):
        assert line.get_label() == text
        assert line.get_linestyle() == "--"
        assert_allclose(line.get_xydata()[:, 0], xdata)
        assert_equal(line.get_xydata()[:, 1], data[i])

    # the 50% and 90% bands, drawn in this order
    assert len(ax.collections) == 2
    for collection, band in zip(ax.collections, (hdr.hdr_50, hdr.hdr_90), strict=True):
        x, sup, inf = _fill_between_data(collection, npts)
        assert_allclose(x, xdata)
        assert_equal(sup, band[0])
        assert_equal(inf, band[1])
        assert_allclose(collection.get_facecolor()[0][:3], to_rgba("gray")[:3])
    assert ax.collections[0].get_alpha() == 0.4
    assert ax.collections[1].get_alpha() == 0.3

    # With outliers, the legend names the outliers only
    assert [t.get_text() for t in ax.get_legend().get_texts()] == out_labels


def test_banddepth_BD2():
    xx = np.arange(500) / 150.0
    y1 = 1 + 0.5 * np.sin(xx)
    y2 = 0.3 + np.sin(xx + np.pi / 6)
    y3 = -0.5 + np.sin(xx + np.pi / 6)
    y4 = -1 + 0.3 * np.cos(xx + np.pi / 6)

    data = np.asarray([y1, y2, y3, y4])
    depth = banddepth(data, method="BD2")
    expected_depth = [0.5, 5.0 / 6, 5.0 / 6, 0.5]
    assert_almost_equal(depth, expected_depth)

    # Plot to visualize why we expect this output
    # fig = plt.figure()
    # ax = fig.add_subplot(111)
    # for ii, yy in enumerate([y1, y2, y3, y4]):
    #    ax.plot(xx, yy, label="y%s" % ii)

    # ax.legend()
    # plt.close(fig)


@pytest.mark.parametrize(
    "curves, expected",
    [
        ([[3, 1, 0], [1, 2, 1], [2, 3, 2], [0, 0, 3]], [0.5] * 4),
        ([[0, 0], [0, 0], [0, 0]], [1] * 3),
        ([[0, 1], [0, 1], [1, 0]], [1, 1, 2 / 3]),
        ([[0, 0], [-1, 0], [1, 0], [0, 1]], [1, 0.5, 0.5, 0.5]),
        # The first two curves cross between the points, only the points count
        ([[0, 2], [2, 0], [0.1, 0.1]], [2 / 3, 2 / 3, 1]),
    ],
)
def test_banddepth_BD2_crossings_and_ties(curves, expected):
    curves = np.asarray(curves)
    assert_equal(banddepth(curves, method="BD2"), expected)
    order = np.arange(len(curves))[::-1]
    assert_equal(banddepth(curves[order], method="BD2"), np.asarray(expected)[order])
    assert_equal(banddepth(curves[:, ::-1], method="BD2"), expected)


@pytest.mark.parametrize(
    "curves, expected",
    [
        (np.ones((5, 3)), np.ones(5)),
        ([[0, 0], [0, 1], [1, 0], [1, 1]], np.full(4, 5 / 6)),
    ],
)
def test_banddepth_MBD_ties(curves, expected):
    curves = np.asarray(curves)
    assert_allclose(banddepth(curves, method="MBD"), expected, rtol=1e-12)


@pytest.mark.parametrize("method", ["BD2", "MBD"])
def test_banddepth_ties_order_invariant(method):
    # Tied values must not make the depth depend on the order of the curves.
    # The depths differ between the curves here, so a permutation of the
    # curves has to permute the depths.
    rng = np.random.default_rng(10691)
    curves = rng.integers(0, 3, size=(8, 5))
    depth = banddepth(curves, method=method)
    assert np.ptp(depth) > 0.1
    for _ in range(5):
        order = rng.permutation(len(curves))
        assert_allclose(
            banddepth(curves[order], method=method), depth[order], rtol=1e-12
        )


def _depth_by_definition(curves, aggregate):
    # Apply the band containment definition directly, without ranking curves.
    counts = np.zeros(len(curves))
    pairs = list(combinations(curves, 2))
    for first, second in pairs:
        lower = np.minimum(first, second)
        upper = np.maximum(first, second)
        counts += aggregate((curves >= lower) & (curves <= upper), axis=1)
    return counts / len(pairs)


@pytest.mark.parametrize(
    "shape", [(2, 1), (4, 3), (25, 4), (12, 17), (8, 65), (6, 129)]
)
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("method, aggregate", [("BD2", np.all), ("MBD", np.mean)])
def test_banddepth_pairwise_reference(shape, ties, method, aggregate):
    rng = np.random.default_rng(7105)
    curves = rng.integers(-2, 3, size=shape) if ties else rng.normal(size=shape)
    original = curves.copy()
    depth = banddepth(curves, method=method)
    assert_allclose(depth, _depth_by_definition(curves, aggregate), rtol=1e-12)
    assert_equal(curves, original)


@pytest.mark.parametrize("method", ["BD2", "MBD"])
@pytest.mark.parametrize("container", [pd.DataFrame, list])
def test_banddepth_array_like(method, container):
    curves = np.random.default_rng(7105).integers(-2, 3, size=(8, 5))
    expected = banddepth(curves, method=method)
    assert_equal(banddepth(container(curves), method=method), expected)


def test_banddepth_MBD(close_figures):
    xx = np.arange(5001) / 5000.0
    y1 = np.zeros(xx.shape)
    y2 = 2 * xx - 1
    y3 = np.ones(xx.shape) * 0.5
    y4 = np.ones(xx.shape) * -0.25

    data = np.asarray([y1, y2, y3, y4])
    depth = banddepth(data, method="MBD")
    expected_depth = [
        5.0 / 6,
        (2 * (0.75 - 3.0 / 8) + 3) / 6,
        3.5 / 6,
        (2 * 3.0 / 8 + 3) / 6,
    ]
    assert_almost_equal(depth, expected_depth, decimal=4)


def _r_curves():
    # 24 curves without ties and their depths from R
    res = pd.read_csv(RESULTS_DIR / "functional_curves.csv")
    return res.filter(regex="^t").to_numpy(), res


@pytest.mark.parametrize("method", ["MBD", "BD2"])
@pytest.mark.parametrize("ties", [False, True])
def test_banddepth_r(ties, method):
    # MBD from fda::fbplot without ties and from roahd::MBD(manage_ties=TRUE)
    # with ties, the El Nino data. BD2 from ddalpha::depthf.BD.
    if ties:
        curves, res = data, pd.read_csv(RESULTS_DIR / "functional_elnino.csv")
    else:
        curves, res = _r_curves()
    assert_allclose(banddepth(curves, method=method), res[method.lower()], rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_fboxplot_central_region_r(close_figures):
    # Median curve and central region for the depths of fda::fbplot, which uses
    # the ceil(n / 2) deepest curves.
    curves, res = _r_curves()
    fig, ax = plt.subplots()
    _, depth, ix_depth, _ = fboxplot(curves, factor=1.5, ax=ax)
    order = np.argsort(-res["mbd"].to_numpy())
    assert_allclose(depth, res["mbd"], rtol=1e-12)
    assert_equal(ix_depth, order)
    assert_equal(ax.lines[0].get_ydata(), curves[order[0]])
    _, low, high = _fill_between_data(ax.collections[1], curves.shape[1])
    assert_equal(high, curves[order[:12]].max(0))
    assert_equal(low, curves[order[:12]].min(0))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "name, factor, outliers",
    [
        ("elnino", 0.5, [22, 25, 32, 33, 47, 48]),
        ("elnino", 0.79, [32, 33, 47, 48]),
        ("elnino", 1, [33, 47, 48]),
        ("elnino", 1.25, [33, 47]),
        ("elnino", 1.5, [47]),
        ("elnino", 2, []),
        ("curves", 0.25, [0, 3, 6, 9, 10, 13, 19, 20, 21, 23]),
        ("curves", 0.5, [0, 3, 9, 13, 19, 20, 23]),
        ("curves", 1, [3, 9, 19]),
        ("curves", 1.5, [3, 19]),
    ],
)
def test_fboxplot_factor_r(close_figures, name, factor, outliers):
    # fda::fbplot, for an odd (El Nino) and an even number of curves
    curves = data if name == "elnino" else _r_curves()[0]
    _, _, _, ix_outliers = fboxplot(curves, factor=factor)
    assert_equal(ix_outliers, outliers)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("wfactor", [None, 2.58])
def test_fboxplot_wfactor_deprecated(close_figures, wfactor):
    # The fences before 0.16, until 0.18
    msg = "will change to factor=1.5" if wfactor is None else "wfactor is deprecated"
    fig, ax = plt.subplots()
    with pytest.warns(FutureWarning, match=msg) as record:
        _, depth, _, ix_outliers = fboxplot(data, wfactor=wfactor, ax=ax)
    assert len(record) == 1
    assert record[0].filename == __file__
    w = 1.5 if wfactor is None else wfactor
    central = data[np.argsort(depth)[::-1][: len(data) // 2]]
    mid = np.median(central, axis=0)
    low, high = central.min(axis=0), central.max(axis=0)
    outside = (data < mid - w * (mid - low)) | (data > mid + w * (high - mid))
    assert_equal(ix_outliers, np.flatnonzero(outside.any(axis=1)))
    assert len(ix_outliers) == (16 if wfactor is None else 4)
    _, y1, y2 = _fill_between_data(ax.collections[1], data.shape[1])
    assert_equal(y1, low)
    assert_equal(y2, high)


def test_fboxplot_invalid_factor():
    with pytest.raises(ValueError, match="Only one of factor and wfactor"):
        fboxplot(data, wfactor=2.58, factor=1.5)
    with pytest.raises(ValueError, match="factor cannot be negative"):
        fboxplot(data, factor=-1)


@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "threshold, use_brute, outliers",
    [
        (0.93, False, [1968, 1982, 1983, 1997, 1998]),
        (0.9, True, [1968, 1972, 1982, 1983, 1997, 1998]),
    ],
)
def test_hdrboxplot_r(close_figures, threshold, use_brute, outliers):
    # prcomp and ks::kde with the same bandwidths. The 90% band is not
    # compared: 1 - 0.9 is rounded, which moves its density level.
    _, hdr = hdrboxplot(
        data,
        alpha=[0.75],
        threshold=threshold,
        bw=[0.05, 0.06],
        use_brute=use_brute,
        rng=12345,
        kernel_rng=12345,
        n_jobs=1,
    )
    res = pd.read_csv(RESULTS_DIR / "functional_hdr.csv")
    assert_equal(labels[hdr.outliers_idx], outliers)
    # fmin, the last step of brute, stops at a tolerance of 1e-4 for the scores
    assert_allclose(hdr.median, res["median"], rtol=1e-4 if use_brute else 1e-7)
    for band, name in ((hdr.hdr_50, "hdr_50"), (hdr.extra_quantiles, "hdr_75")):
        upper, lower = band
        # The optimizers stop inside the region, so that the bands are too
        # narrow, by up to 0.02 with brute and much more without it. The widths
        # of the bands are 1.3 to 3.3.
        assert np.all(upper <= res[f"{name}.sup"] + 1e-6)
        assert np.all(lower >= res[f"{name}.inf"] - 1e-6)
        if use_brute:
            assert_allclose(upper, res[f"{name}.sup"], rtol=0, atol=0.02)
            assert_allclose(lower, res[f"{name}.inf"], rtol=0, atol=0.02)


def test_banddepth_invalid_method_raises():
    data = np.asarray([np.arange(10), np.arange(10) + 1.0])
    with pytest.raises(ValueError, match="method"):
        banddepth(data, method="not-a-method")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "factor, expected",
    [
        # 1997 is the only curve outside the fences for this factor
        (1.5, [47]),
        (1.25, [33, 47]),
        (0.79, [32, 33, 47, 48]),
    ],
)
def test_fboxplot_outlier_colors(close_figures, factor, expected):
    # The outliers are colored from the first to the last color of the
    # colormap; a single outlier has the first color
    fig, ax = plt.subplots()
    _, _, _, ix_outliers = fboxplot(data, labels=labels, factor=factor, ax=ax)
    assert_equal(ix_outliers, expected)

    # the median, then the outliers
    assert len(ax.lines) == 1 + len(expected)
    cmap = mpl.colormaps["rainbow_r"]
    for ii, (line, ix) in enumerate(zip(ax.lines[1:], expected, strict=True)):
        assert_equal(line.get_xydata()[:, 1], data[ix])
        assert_allclose(
            to_rgba(line.get_color()), cmap(ii / max(len(expected) - 1, 1))
        )
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == [str(labels[ix]) for ix in expected]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_fboxplot_rainbowplot_invalid_method_raises(close_figures):
    data = np.asarray([np.arange(10), np.arange(10) + 1.0, np.arange(10) - 1.0])
    with pytest.raises(ValueError, match="method"):
        fboxplot(data, method="not-a-method", factor=1.5)
    with pytest.raises(ValueError, match="method"):
        rainbowplot(data, method="not-a-method")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("factor, expected", [(2, []), (1.25, [33, 47])])
def test_fboxplot_outliers_index(close_figures, factor, expected):
    # The indices of the outliers can select them, also when there are none:
    # the El Nino curves have no outlier for a factor of 2
    fig, ax = plt.subplots()
    _, _, _, ix_outliers = fboxplot(data, factor=factor, ax=ax)
    assert ix_outliers.dtype.kind == "i"
    assert_equal(ix_outliers, expected)
    assert data[ix_outliers].shape == (len(expected), data.shape[1])
    # the median line, then one line for each outlier
    assert len(ax.lines) == 1 + len(expected)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_fboxplot_rainbowplot(close_figures):
    # Test fboxplot and rainbowplot together, is much faster.
    def harmfunc(t, rs):
        """Test function, combination of a few harmonic terms."""
        # Constant, 0 with p=0.9, 1 with p=1 - for creating outliers
        ci = int(rs.random() > 0.9)
        a1i = rs.random() * 0.05
        a2i = rs.random() * 0.05
        b1i = (0.15 - 0.1) * rs.random() + 0.1
        b2i = (0.15 - 0.1) * rs.random() + 0.1

        func = (1 - ci) * (a1i * np.sin(t) + a2i * np.cos(t)) + ci * (
            b1i * np.sin(t) + b2i * np.cos(t)
        )

        return func

    rs = np.random.RandomState(1234567)
    # Some basic test data, Model 6 from Sun and Genton.
    t = np.linspace(0, 2 * np.pi, 250)
    data = [harmfunc(t, rs) for _ in range(20)]

    # fboxplot test
    fig = plt.figure()
    ax = fig.add_subplot(111)
    _, depth, ix_depth, ix_outliers = fboxplot(data, factor=1.5, ax=ax)

    ix_expected = np.array(
        [13, 4, 15, 19, 8, 6, 3, 16, 9, 7, 1, 5, 2, 12, 17, 11, 14, 10, 0, 18]
    )
    assert_equal(ix_depth, ix_expected)
    # the only curve with ci=1
    assert_equal(ix_outliers, [18])

    # rainbowplot test (re-uses depth variable)
    xdata = np.arange(data[0].size)
    _ = rainbowplot(data, xdata=xdata, depth=depth, cmap=plt.cm.rainbow)


def _fboxplot_by_definition(curves, depth, factor):
    # The median is the deepest curve, the central region the envelope of the
    # deepest half. A curve is an outlier if it is outside the fences at any
    # point; the outer region is the envelope of the other curves.
    order = np.argsort(depth)[::-1]
    central = curves[order[: int(np.ceil(len(curves) / 2))]]
    lower = central.min(axis=0)
    upper = central.max(axis=0)
    lower_fence = lower - factor * (upper - lower)
    upper_fence = upper + factor * (upper - lower)
    outside = ((curves > upper_fence) | (curves < lower_fence)).any(axis=1)
    return {
        "order": order,
        "median": curves[order[0]],
        "lower": lower,
        "upper": upper,
        "outliers": np.flatnonzero(outside),
        "lower_nonout": curves[~outside].min(axis=0),
        "upper_nonout": curves[~outside].max(axis=0),
    }


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("method, aggregate", [("MBD", np.mean), ("BD2", np.all)])
def test_fboxplot_plot_data(close_figures, method, aggregate):
    # Everything the plot shows, read back from the artists, against the
    # definition of the functional boxplot and of the band depth.
    # every third year for BD2, which is slower and has more ties
    step = 1 if method == "MBD" else 3
    curves = data[::step]
    curve_labels = labels[::step]
    xdata = 3.0 + 2.0 * np.arange(curves.shape[1])
    factor = 0.79 if method == "MBD" else 0.5
    fig, ax = plt.subplots()
    _, depth, ix_depth, ix_outliers = fboxplot(
        curves,
        xdata=xdata,
        labels=curve_labels,
        method=method,
        factor=factor,
        ax=ax,
    )
    expected_depth = _depth_by_definition(curves, aggregate)
    assert_allclose(depth, expected_depth, rtol=1e-12)
    # The order of tied depths depends on the sort, so that the rest is
    # checked for the order of the returned depth
    assert_equal(depth[ix_depth], np.sort(depth)[::-1])
    expected = _fboxplot_by_definition(curves, depth, factor)
    assert_equal(ix_depth, expected["order"])
    assert_equal(ix_outliers, expected["outliers"])
    assert len(ix_outliers) > 1
    npts = curves.shape[1]

    # outer region first, then the central 50% region
    assert len(ax.collections) == 2
    for collection, low, high, color in zip(
        ax.collections,
        (expected["lower_nonout"], expected["lower"]),
        (expected["upper_nonout"], expected["upper"]),
        ((0.75, 0.75, 0.75), (0.5, 0.5, 0.5)),
        strict=True,
    ):
        x, y1, y2 = _fill_between_data(collection, npts)
        assert_allclose(x, xdata)
        assert_allclose(y1, low, rtol=1e-12)
        assert_allclose(y2, high, rtol=1e-12)
        assert_allclose(collection.get_facecolor()[0], to_rgba(color))

    # the median, then one line per outlier, in the color of the colormap
    lines = ax.lines
    assert len(lines) == 1 + len(ix_outliers)
    median = lines[0]
    assert_allclose(median.get_xydata()[:, 0], xdata)
    assert_equal(median.get_xydata()[:, 1], expected["median"])
    assert median.get_linewidth() == 2
    assert_allclose(to_rgba(median.get_color()), to_rgba("k"))
    cmap = mpl.colormaps["rainbow_r"]
    for ii, (line, ix) in enumerate(zip(lines[1:], ix_outliers, strict=True)):
        assert_allclose(line.get_xydata()[:, 0], xdata)
        assert_equal(line.get_xydata()[:, 1], curves[ix])
        assert line.get_linewidth() == 1
        assert_allclose(
            to_rgba(line.get_color()), cmap(ii / (len(ix_outliers) - 1))
        )
    # the legend names the outliers
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == [str(curve_labels[ix]) for ix in ix_outliers]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("draw_nonout", [False, True])
def test_fboxplot_plot_opts(close_figures, draw_nonout):
    cmap = mpl.colormaps["viridis"]
    plot_opts = {
        "cmap_outliers": cmap,
        "c_inner": "tab:blue",
        "c_outer": "tab:orange",
        "c_median": "tab:red",
        "lw_outliers": 2.5,
        "lw_median": 4,
        "draw_nonout": draw_nonout,
    }
    fig, ax = plt.subplots()
    _, depth, ix_depth, ix_outliers = fboxplot(
        data, factor=0.79, plot_opts=plot_opts, ax=ax
    )
    expected = _fboxplot_by_definition(data, depth, 0.79)
    assert_equal(ix_outliers, expected["outliers"])
    npts = data.shape[1]
    xdata = np.arange(npts)
    assert len(ix_outliers) == 4

    outer, inner = ax.collections
    assert_allclose(outer.get_facecolor()[0], to_rgba("tab:orange"))
    assert_allclose(inner.get_facecolor()[0], to_rgba("tab:blue"))
    _, y1, y2 = _fill_between_data(outer, npts)
    assert_allclose(y1, expected["lower_nonout"], rtol=1e-12)
    assert_allclose(y2, expected["upper_nonout"], rtol=1e-12)
    _, y1, y2 = _fill_between_data(inner, npts)
    assert_allclose(y1, expected["lower"], rtol=1e-12)
    assert_allclose(y2, expected["upper"], rtol=1e-12)

    median, *rest = ax.lines
    assert_allclose(to_rgba(median.get_color()), to_rgba("tab:red"))
    assert median.get_linewidth() == 4
    assert_equal(median.get_xydata()[:, 1], expected["median"])
    outliers, nonout = rest[: len(ix_outliers)], rest[len(ix_outliers) :]
    for ii, (line, ix) in enumerate(zip(outliers, ix_outliers, strict=True)):
        assert_allclose(to_rgba(line.get_color()), cmap(ii / 3))
        assert line.get_linewidth() == 2.5
        assert_equal(line.get_xydata()[:, 1], data[ix])
    ix_nonout = np.setdiff1d(np.arange(len(data)), ix_outliers)
    if draw_nonout:
        # every curve that is not an outlier, thin and black
        assert len(nonout) == len(ix_nonout)
        for line, ix in zip(nonout, ix_nonout, strict=True):
            assert_allclose(line.get_xydata()[:, 0], xdata)
            assert_equal(line.get_xydata()[:, 1], data[ix])
            assert line.get_linewidth() == 0.5
            assert_allclose(to_rgba(line.get_color()), to_rgba("k"))
    else:
        assert nonout == []


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_fboxplot_rainbowplot_depth_argument(close_figures):
    # The depth, or any other order statistic, decides the order: here the
    # first curve is the most central, the last one the least central
    depth = np.arange(len(data))[::-1] / len(data)
    factor = 0.25
    expected = _fboxplot_by_definition(data, depth, factor)
    assert_equal(expected["order"], np.arange(len(data)))
    assert_equal(expected["outliers"], [32, 33, 47, 48])
    # the central half is made of the first curves
    assert_equal(expected["lower"], data[:31].min(axis=0))
    assert_equal(expected["upper"], data[:31].max(axis=0))

    fig, ax = plt.subplots()
    _, depth_out, ix_depth, ix_outliers = fboxplot(
        data, depth=depth, factor=factor, ax=ax
    )
    assert_equal(depth_out, depth)
    assert_equal(ix_depth, expected["order"])
    assert_equal(ix_outliers, expected["outliers"])
    assert_equal(ax.lines[0].get_xydata()[:, 1], data[0])
    _, y1, y2 = _fill_between_data(ax.collections[1], data.shape[1])
    assert_equal(y1, expected["lower"])
    assert_equal(y2, expected["upper"])

    fig, ax = plt.subplots()
    rainbowplot(data, depth=depth, ax=ax)
    # one line per curve in the order of the depth, then the median again
    assert len(ax.lines) == len(data) + 1
    for ii, line in enumerate(ax.lines[:-1]):
        assert_equal(line.get_xydata()[:, 1], data[ii])
    assert_equal(ax.lines[-1].get_xydata()[:, 1], data[0])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("function", [fboxplot, rainbowplot])
@pytest.mark.parametrize("size", [len(data) - 1, len(data) + 1])
def test_fboxplot_rainbowplot_depth_wrong_size(close_figures, function, size):
    kwargs = {"factor": 1.5} if function is fboxplot else {}
    with pytest.raises(ValueError, match="not of correct size"):
        function(data, depth=np.arange(size, dtype=float), **kwargs)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("use_cmap", [False, True])
@pytest.mark.parametrize("use_depth", [False, True])
def test_rainbowplot_plot_data(close_figures, use_cmap, use_depth):
    # one line per curve, in the order of the depth, colored by the colormap
    # from the deepest to the least deep curve, and the median in black on top
    xdata = 3.0 + 2.0 * np.arange(data.shape[1])
    cmap = mpl.colormaps["viridis" if use_cmap else "rainbow_r"]
    depth = None
    if use_depth:
        depth = np.random.default_rng(10691).permutation(len(data)).astype(float)
    fig, ax = plt.subplots()
    out = rainbowplot(
        data,
        xdata=xdata,
        depth=depth,
        cmap=cmap if use_cmap else None,
        ax=ax,
    )
    assert out is fig
    if depth is None:
        depth = _depth_by_definition(data, np.mean)
        # no tied depths
        assert len(np.unique(depth)) == len(data)
    order = np.argsort(depth)[::-1]
    nobs = len(data)
    assert len(ax.lines) == nobs + 1
    for ii, line in enumerate(ax.lines[:nobs]):
        assert_allclose(line.get_xydata()[:, 0], xdata)
        assert_equal(line.get_xydata()[:, 1], data[order[ii]])
        assert_allclose(to_rgba(line.get_color()), cmap(ii / (nobs - 1.0)))
    median = ax.lines[nobs]
    assert_equal(median.get_xydata()[:, 1], data[order[0]])
    assert median.get_linewidth() == 2
    assert_allclose(to_rgba(median.get_color()), to_rgba("k"))


class _RecordingExecutor:
    """Stand-in for ProcessPoolExecutor that records the number of workers."""

    sizes = []

    def __init__(self, max_workers=None):
        type(self).sizes.append(max_workers)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def map(self, func, iterable, chunksize=1):
        # Round trip each task through pickle, as a process pool does.
        return (func(pickle.loads(pickle.dumps(task))) for task in iterable)


def _exit_worker(args):
    # Module level, so that a worker process can unpickle it.
    os._exit(1)


@pytest.mark.parametrize(
    "physical, usable, expected",
    [(4, 24, 4), (12, 24, 8), (16, 16, 8), (None, 6, 6), (12, 2, 2), (None, 1, 1)],
)
def test_hdr_default_jobs(monkeypatch, physical, usable, expected):
    monkeypatch.setattr(functional, "_physical_cpu_count", lambda: physical)
    monkeypatch.setattr(functional, "_usable_cpu_count", lambda: usable)
    assert functional._default_hdr_jobs() == expected


def test_hdr_physical_cpu_count_cpuinfo(monkeypatch, tmp_path):
    # 2 sockets x 2 cores x 2 hyperthreads: 8 logical CPUs, 4 physical cores
    blocks = []
    for logical, (socket, core) in enumerate(
        [(0, 0), (0, 1), (1, 0), (1, 1)] * 2
    ):
        blocks.append(
            f"processor\t: {logical}\nphysical id\t: {socket}\n"
            f"core id\t\t: {core}\nflags\t\t: fpu\n"
        )
    cpuinfo = "\n".join(blocks)
    monkeypatch.setitem(sys.modules, "psutil", None)
    path = tmp_path / "cpuinfo"
    path.write_text(cpuinfo, encoding="ascii")
    monkeypatch.setattr(functional, "_CPUINFO", path)
    assert functional._physical_cpu_count() == 4


def test_hdr_physical_cpu_count_unknown(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(functional, "_CPUINFO", tmp_path / "missing")
    assert functional._physical_cpu_count() is None


def _cpuinfo(cores):
    # one block per logical CPU, a blank line after each; one more per core
    # for the second hyperthread
    blocks = []
    for logical, (socket, core) in enumerate(cores):
        blocks.append(
            f"processor\t: {logical}\nphysical id\t: {socket}\n"
            f"core id\t\t: {core}\nflags\t\t: fpu\n"
        )
    return "\n".join(blocks)


_NO_CORE_ID = "processor\t: 0\nflags\t\t: fpu\n\nprocessor\t: 1\nflags\t\t: fpu\n"


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "usable, physical, expected",
    [
        # the CPUs the process may use: process_cpu_count (Python 3.13+), else
        # sched_getaffinity (not on Windows or macOS), else cpu_count; None
        # (unknown) counts as one CPU
        (("process_cpu_count", 3), None, [3, 3]),
        (("process_cpu_count", None), None, []),
        (("sched_getaffinity", {0, 1}), None, [2, 2]),
        (("cpu_count", 3), None, [3, 3]),
        (("cpu_count", None), None, []),
        # physical cores: psutil, else /proc/cpuinfo, else the usable CPUs
        (("process_cpu_count", 8), ("psutil", 3), [3, 3]),
        (("process_cpu_count", 8), ("psutil", None), [4, 4]),
        (("process_cpu_count", 8), ("cpuinfo", [(0, 0), (0, 1), (1, 0)] * 2), [3, 3]),
        (("process_cpu_count", 3), ("cpuinfo", _NO_CORE_ID), [3, 3]),
    ],
    ids=[
        "process_cpu_count",
        "process_cpu_count-none",
        "sched_getaffinity",
        "cpu_count",
        "cpu_count-none",
        "psutil",
        "psutil-none-no-cpuinfo",
        "cpuinfo",
        "cpuinfo-without-core-id",
    ],
)
def test_hdr_default_n_jobs_from_cpu_counts(
    monkeypatch, tmp_path, close_figures, usable, physical, expected
):
    # n_jobs=None: the number of workers comes from the counts of CPUs, here
    # faked, and is never more than the 4 points of the curves. The workers
    # are not started: the pool is replaced by one that runs the tasks here.
    api, count = usable
    # the functions that come before the one under test are absent
    if api != "process_cpu_count":
        monkeypatch.delattr(os, "process_cpu_count", raising=False)
    if api == "cpu_count":
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    if api == "sched_getaffinity":
        monkeypatch.setattr(os, api, lambda pid: count, raising=False)
    else:
        monkeypatch.setattr(os, api, lambda: count, raising=False)

    cpuinfo = tmp_path / "cpuinfo"
    monkeypatch.setattr(functional, "_CPUINFO", cpuinfo)
    monkeypatch.setitem(sys.modules, "psutil", None)  # not installed
    if physical is not None:
        source, value = physical
        if source == "psutil":
            fake = types.SimpleNamespace(cpu_count=lambda logical: value)
            monkeypatch.setitem(sys.modules, "psutil", fake)
        else:
            text = value if isinstance(value, str) else _cpuinfo(value)
            cpuinfo.write_text(text, encoding="ascii")

    monkeypatch.setattr(_RecordingExecutor, "sizes", [])
    monkeypatch.setattr(functional, "ProcessPoolExecutor", _RecordingExecutor)
    hdrboxplot(data[:, :4], ncomp=1, use_brute=True, kernel_rng=1234567)
    # one pool per quantile band: hdr_90 and hdr_50
    assert _RecordingExecutor.sizes == expected


@pytest.mark.parametrize("n_jobs", [0, -1, 2.5, True, "2"])
def test_hdr_n_jobs_invalid(n_jobs):
    with pytest.raises((TypeError, ValueError)):
        hdrboxplot(data, n_jobs=n_jobs)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "n_jobs, expected",
    [(None, [3, 3]), (2, [2, 2]), (20, [4, 4]), (1, [])],
)
def test_hdr_pool_size(monkeypatch, close_figures, n_jobs, expected):
    monkeypatch.setattr(functional, "_default_hdr_jobs", lambda: 3)
    monkeypatch.setattr(_RecordingExecutor, "sizes", [])
    monkeypatch.setattr(functional, "ProcessPoolExecutor", _RecordingExecutor)
    # 4 curve points: never more than 4 worker processes
    hdrboxplot(data[:, :4], rng=12345, kernel_rng=1234567, n_jobs=n_jobs)
    # one pool per quantile band: hdr_90 and hdr_50
    assert _RecordingExecutor.sizes == expected


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_dead_worker_raises(monkeypatch, close_figures):
    # A worker that dies must raise, not hang (multiprocessing.Pool would
    # replace the worker, lose its task and wait forever).
    monkeypatch.setattr(functional, "_min_max_band", _exit_worker)
    with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
        with pytest.raises(BrokenProcessPool):
            hdrboxplot(data[:, :4], rng=12345, kernel_rng=1234567, n_jobs=2)


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_results_do_not_depend_on_n_jobs(close_figures):
    # 12 curve points spread over 2 and 3 workers. Tasks sent together in one
    # chunk would share one unpickled copy of rng, and n_jobs=1 must give
    # each task its own copy too.
    results = {}
    for n_jobs in (1, 2, 3):
        # The worker pool forks, which warns when the process is threaded
        with warns_or_none(
            DeprecationWarning, match=r"This process \(pid=\d+\) is"
        ):
            _, hdr = hdrboxplot(
                data,
                alpha=[0.7],
                rng=12345,
                kernel_rng=1234567,
                n_jobs=n_jobs,
            )
        results[n_jobs] = hdr
    for n_jobs in (2, 3):
        for attr in ("median", "hdr_50", "hdr_90", "extra_quantiles"):
            assert_allclose(
                np.asarray(getattr(results[n_jobs], attr)),
                np.asarray(getattr(results[1], attr)),
                rtol=0,
                atol=0,
            )


@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdrboxplot_bands_r(close_figures):
    # R 4.6.2: principal components of the standardized data from prcomp, the
    # density from ks::kde (ks 1.15.4) with H = diag(bw**2), and the extrema of
    # each month over the region by root finding on rays from the mode
    _, hdr = hdrboxplot(
        data,
        alpha=[0.75],
        bw=[0.05, 0.06],
        rng=12345,
        kernel_rng=12345,
        n_jobs=1,
    )
    res = pd.read_csv(Path(__file__).parent / "results" / "functional_hdr.csv")
    for band, name in ((hdr.hdr_50, "hdr_50"), (hdr.extra_quantiles, "hdr_75")):
        upper, lower = band
        # atol: the search converges to about 3e-4 for bands of width 1.3 to 3.3
        assert_allclose(upper, res[f"{name}.sup"], rtol=0, atol=1e-3)
        assert_allclose(lower, res[f"{name}.inf"], rtol=0, atol=1e-3)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdrboxplot_band_beyond_scores(close_figures):
    # With one component the region of the 0.99 band ends beyond the smallest
    # and the largest score, at roots of density - level
    bw = 0.05
    _, hdr = hdrboxplot(
        data,
        ncomp=1,
        alpha=[0.99],
        bw=[bw],
        rng=12345,
        kernel_rng=12345,
        n_jobs=1,
    )
    pca = PCA(data, ncomp=1)
    scores = pca.factors[:, 0]

    def density(x):
        return norm.pdf(x, scores, bw).mean()

    level = np.percentile([density(x) for x in scores], 1, method="midpoint")
    grid = np.linspace(scores.min() - 1, scores.max() + 1, 2001)
    above = np.nonzero([density(x) > level for x in grid])[0]
    ends = [
        brentq(lambda x: density(x) - level, grid[i], grid[i + 1])
        for i in (above[0] - 1, above[-1])
    ]
    assert ends[0] < scores.min() or ends[1] > scores.max()
    # the curves are linear in the score
    curves = pca.project()
    i, j = np.argmin(scores), np.argmax(scores)
    slope = (curves[j] - curves[i]) / (scores[j] - scores[i])
    ends = curves[i] + np.multiply.outer(np.subtract(ends, scores[i]), slope)
    upper, lower = hdr.extra_quantiles
    # atol: the search converges to about 3e-4
    assert_allclose(upper, ends.max(0), rtol=0, atol=1e-3)
    assert_allclose(lower, ends.min(0), rtol=0, atol=1e-3)
