from statsmodels.compat.python import PYTHON_IMPL_WASM

from concurrent.futures.process import BrokenProcessPool
from itertools import combinations
import os
import pickle
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest

from statsmodels.datasets import elnino
from statsmodels.graphics import functional
from statsmodels.graphics.functional import (
    banddepth,
    fboxplot,
    hdrboxplot,
    rainbowplot,
)
from statsmodels.tools.testing import warns_or_none

try:
    import matplotlib.pyplot as plt
except ImportError:
    pass


data = elnino.load()
data.raw_data = np.asarray(data.raw_data)
labels = data.raw_data[:, 0].astype(int)
data = data.raw_data[:, 1:]


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Matplotlib uses different backend in WASM"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_basic(close_figures):
    try:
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
    except OSError:
        pytest.xfail("Multiprocess randomly crashes in Windows testing")


@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_basic_brute(close_figures):
    try:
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
    except OSError:
        pytest.xfail("Multiprocess randomly crashes in Windows testing")


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_plot(close_figures):
    fig = plt.figure()
    ax = fig.add_subplot(111)

    try:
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
    except OSError:
        pytest.xfail("Multiprocess randomly crashes in Windows testing")


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_alpha(close_figures):
    alpha = [0.7]
    try:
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
    except OSError:
        pytest.xfail("Multiprocess randomly crashes in Windows testing")


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_multiple_alpha(close_figures):
    try:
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
    except OSError:
        pytest.xfail("Multiprocess randomly crashes in Windows testing")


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
    try:
        # The worker pool forks, which warns when the process is threaded (platform dependent)
        with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
            hdrboxplot(data, alpha=alpha, threshold=0.93, **kwargs)
        with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
            _, reused = hdrboxplot(data, alpha=alpha, threshold=0.95, **kwargs)
        with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
            _, fresh = hdrboxplot(data, alpha=[0.8], threshold=0.95, **kwargs)
    except OSError:
        pytest.xfail("Multiprocess randomly crashes in Windows testing")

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
    try:
        # The worker pool forks, which warns when the process is threaded (platform dependent)
        with warns_or_none(DeprecationWarning, match=r"This process \(pid=\d+\) is"):
            _, hdr = hdrboxplot(
                data, alpha=alpha, threshold=0.93, rng=12345, kernel_rng=1234567
            )
        assert alpha == [0.8]
        labels_pos = np.all(np.isin(data, hdr.outliers).reshape(data.shape), axis=1)
        outliers = labels[labels_pos]
        assert_equal([1968, 1982, 1983, 1997, 1998], outliers)
    except OSError:
        pytest.xfail("Multiprocess randomly crashes in Windows testing")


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
    try:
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
    except OSError:
        pytest.xfail("Multiprocess randomly crashes in Windows testing")


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Multiprocessing is not supported in WASM/Pyodide"
)
@pytest.mark.slow
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_hdr_ncomp(close_figures):
    try:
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
    except OSError:
        pytest.xfail("Multiprocess randomly crashes in Windows testing")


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


@pytest.mark.parametrize(
    "shape", [(2, 1), (4, 3), (25, 4), (12, 17), (8, 65), (6, 129)]
)
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("method, aggregate", [("BD2", np.all), ("MBD", np.mean)])
def test_banddepth_pairwise_reference(shape, ties, method, aggregate):
    rng = np.random.default_rng(7105)
    curves = rng.integers(-2, 3, size=shape) if ties else rng.normal(size=shape)
    original = curves.copy()
    # Apply the band containment definition directly, without ranking curves.
    counts = np.zeros(len(curves))
    pairs = list(combinations(curves, 2))
    for first, second in pairs:
        lower = np.minimum(first, second)
        upper = np.maximum(first, second)
        counts += aggregate((curves >= lower) & (curves <= upper), axis=1)
    depth = banddepth(curves, method=method)
    assert_allclose(depth, counts / len(pairs), rtol=1e-12)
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


def test_banddepth_invalid_method_raises():
    data = np.asarray([np.arange(10), np.arange(10) + 1.0])
    with pytest.raises(ValueError, match="method"):
        banddepth(data, method="not-a-method")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_fboxplot_rainbowplot_invalid_method_raises(close_figures):
    data = np.asarray([np.arange(10), np.arange(10) + 1.0, np.arange(10) - 1.0])
    with pytest.raises(ValueError, match="method"):
        fboxplot(data, method="not-a-method")
    with pytest.raises(ValueError, match="method"):
        rainbowplot(data, method="not-a-method")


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
    _, depth, ix_depth, ix_outliers = fboxplot(data, wfactor=2, ax=ax)

    ix_expected = np.array(
        [13, 4, 15, 19, 8, 6, 3, 16, 9, 7, 1, 5, 2, 12, 17, 11, 14, 10, 0, 18]
    )
    assert_equal(ix_depth, ix_expected)
    ix_expected2 = np.array([2, 11, 17, 18])
    assert_equal(ix_outliers, ix_expected2)

    # rainbowplot test (re-uses depth variable)
    xdata = np.arange(data[0].size)
    _ = rainbowplot(data, xdata=xdata, depth=depth, cmap=plt.cm.rainbow)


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
    try:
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
    except OSError:
        pytest.xfail("Multiprocess randomly crashes in Windows testing")
    for n_jobs in (2, 3):
        for attr in ("median", "hdr_50", "hdr_90", "extra_quantiles"):
            assert_allclose(
                np.asarray(getattr(results[n_jobs], attr)),
                np.asarray(getattr(results[1], attr)),
                rtol=0,
                atol=0,
            )
