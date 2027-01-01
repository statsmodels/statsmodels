from statsmodels.compat.python import PYTHON_IMPL_WASM, lmap

import calendar
from contextlib import ExitStack
from datetime import date
from io import BytesIO
import locale

import numpy as np
from numpy.testing import assert_, assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import signal, stats
from scipy.linalg import toeplitz

from statsmodels.datasets import elnino, macrodata
from statsmodels.graphics.tsaplots import (
    month_plot,
    plot_accf_grid,
    plot_acf,
    plot_ccf,
    plot_pacf,
    plot_pccf,
    plot_predict,
    quarter_plot,
    seasonal_diagnostic_plot,
    seasonal_plot,
)
from statsmodels.tsa import arima_process as tsp, stattools
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.stattools import ccf, pccf

try:
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba
except ImportError:
    pass


def _ar1_series(seed, nobs=80, phi=0.6):
    rng = np.random.default_rng(seed)
    return signal.lfilter([1.0], [1.0, -phi], rng.standard_normal(nobs))


def _two_series(seed, nobs=80):
    # y depends on the previous value of x, so the cross-correlations at the
    # first lags are not zero
    x = _ar1_series(seed, nobs, 0.5)
    rng = np.random.default_rng(seed + 1)
    y = 0.6 * np.r_[0.0, x[:-1]] + signal.lfilter(
        [1.0], [1.0, -0.3], rng.standard_normal(nobs)
    )
    return x, y


def _acf_direct(x, nlags, adjusted=False):
    # autocorrelations from the definition, lags 0, ..., nlags
    nobs = x.shape[0]
    xc = x - x.mean()
    acov = np.array([xc[k:] @ xc[: nobs - k] for k in range(nlags + 1)])
    acov /= nobs - np.arange(nlags + 1) if adjusted else nobs
    return acov / acov[0]


def _bartlett_halfwidth(r, nobs, alpha):
    # z * se(r_k) with se(r_k)**2 = (1 + 2 * sum_{i < k} r_i**2) / nobs, so
    # that the standard error of r_1 is 1 / sqrt(nobs); r_0 = 1 has no error
    var = np.zeros(r.shape[0])
    for k in range(1, r.shape[0]):
        var[k] = (1 + 2 * np.sum(r[1:k] ** 2)) / nobs
    return stats.norm.ppf(1 - alpha / 2) * np.sqrt(var)


def _pacf_yw_direct(x, nlags, adjusted):
    # the last coefficient of the AR(k) fitted by the Yule-Walker equations
    r = _acf_direct(x, nlags, adjusted)
    out = [1.0]
    for k in range(1, nlags + 1):
        out.append(np.linalg.solve(toeplitz(r[:k]), r[1 : k + 1])[-1])
    return np.array(out)


def _pacf_ols_direct(x, nlags):
    # the last coefficient of the regression of x_t on a constant and
    # x_{t-1}, ..., x_{t-k}, over the t for which all of them exist
    nobs = x.shape[0]
    out = [1.0]
    for k in range(1, nlags + 1):
        lagged = [x[k - j : nobs - j] for j in range(1, k + 1)]
        exog = np.column_stack([np.ones(nobs - k)] + lagged)
        out.append(np.linalg.lstsq(exog, x[k:], rcond=None)[0][-1])
    return np.array(out)


def _ccf_direct(x, y, nlags, adjusted=False):
    # element k is the correlation between x[t + k] and y[t]
    nobs = x.shape[0]
    xc = x - x.mean()
    yc = y - y.mean()
    ccov = np.array([xc[k:] @ yc[: nobs - k] for k in range(nlags + 1)])
    ccov /= nobs - np.arange(nlags + 1) if adjusted else nobs
    return ccov / (x.std() * y.std())


def _pccf_ols_direct(x, y, nlags):
    # the correlation between x_t and y_{t+h} after the regression of each on
    # a constant and the intervening observations of both series
    nobs = x.shape[0]
    out = []
    for h in range(1, nlags + 1):
        t = np.arange(nobs - h)
        controls = [x[t + j] for j in range(1, h)] + [y[t + j] for j in range(1, h)]
        exog = np.column_stack([np.ones(t.shape[0])] + controls)
        resid = []
        for target in (x[t], y[t + h]):
            coef = np.linalg.lstsq(exog, target, rcond=None)[0]
            resid.append(target - exog @ coef)
        out.append(np.corrcoef(resid[0], resid[1])[0, 1])
    return np.array(out)


def _assert_band(ax, band_lags, half):
    # The confidence band is a fill_between polygon centred on 0 with
    # half-width half at band_lags; the outer lags are widened by 0.5
    bands = [coll for coll in ax.collections if not isinstance(coll, LineCollection)]
    assert len(bands) == 1
    xs = np.asarray(band_lags, dtype=float).copy()
    xs[np.argmin(xs)] -= 0.5
    xs[np.argmax(xs)] += 0.5
    expected = np.r_[np.column_stack((xs, -half)), np.column_stack((xs, half))]
    vertices = bands[0].get_paths()[0].vertices
    assert_allclose(
        np.unique(vertices, axis=0), np.unique(expected, axis=0), rtol=1e-10
    )


def _assert_stems(ax, plot_lags, values):
    # the vertical lines run from 0 to the value at each lag
    vlines = [coll for coll in ax.collections if isinstance(coll, LineCollection)]
    assert len(vlines) == 1
    segments = np.asarray(vlines[0].get_segments())
    assert_equal(segments[:, :, 0], np.column_stack((plot_lags, plot_lags)))
    assert_allclose(
        segments[:, :, 1],
        np.column_stack((np.zeros(len(plot_lags)), values)),
        rtol=1e-8,
        atol=1e-12,
    )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_acf(close_figures):
    # Just test that it runs.
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ar = np.r_[1.0, -0.9]
    ma = np.r_[1.0, 0.9]
    armaprocess = tsp.ArmaProcess(ar, ma)
    rs = np.random.RandomState(1234)
    acf = armaprocess.generate_sample(100, distrvs=rs.standard_normal)
    plot_acf(acf, ax=ax, lags=10)
    plot_acf(acf, ax=ax)
    plot_acf(acf, ax=ax, alpha=None)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "kwargs, lags",
    [
        # 80 observations: the default is lags 0, ..., ceil(10 * log10(80))
        pytest.param({}, np.arange(21), id="default"),
        pytest.param({"lags": 8}, np.arange(9), id="int"),
        pytest.param({"lags": 8, "zero": False}, np.arange(1, 9), id="int-no-zero"),
        pytest.param({"lags": [0, 2, 5]}, np.array([0, 2, 5]), id="list-zero"),
        pytest.param({"lags": [1, 3, 4]}, np.array([1, 3, 4]), id="list"),
        pytest.param({"lags": 8, "adjusted": True}, np.arange(9), id="adjusted"),
        pytest.param({"lags": 8, "fft": True}, np.arange(9), id="fft"),
        pytest.param(
            {"lags": 8, "bartlett_confint": False}, np.arange(9), id="no-bartlett"
        ),
        pytest.param({"lags": 8, "alpha": 0.2}, np.arange(9), id="alpha"),
        pytest.param({"lags": 8, "alpha": None}, np.arange(9), id="no-alpha"),
        pytest.param({"lags": 8, "use_vlines": False}, np.arange(9), id="no-vlines"),
    ],
)
def test_plot_acf_values(kwargs, lags, close_figures):
    x = _ar1_series(20261207)
    fig, ax = plt.subplots()

    assert plot_acf(x, ax=ax, **kwargs) is fig

    r = _acf_direct(x, lags.max(), adjusted=kwargs.get("adjusted", False))
    line = ax.lines[-1]
    assert_equal(line.get_xdata(), lags)
    # a different summation order than the code under test
    assert_allclose(line.get_ydata(), r[lags], rtol=1e-8, atol=1e-12)
    assert line.get_marker() == "o"
    assert line.get_markersize() == 5
    assert line.get_linestyle() == "None"
    assert ax.get_title() == "Autocorrelation"
    assert_allclose(ax.get_ylim(), (-1, 1))

    if kwargs.get("use_vlines", True):
        _assert_stems(ax, lags, r[lags])
        # the line at 0
        assert_equal(ax.lines[0].get_ydata(), [0, 0])
    else:
        assert len(ax.lines) == 1
        assert not [c for c in ax.collections if isinstance(c, LineCollection)]

    alpha = kwargs.get("alpha", 0.05)
    if alpha is None:
        assert not [c for c in ax.collections if not isinstance(c, LineCollection)]
        return
    nobs = x.shape[0]
    if kwargs.get("bartlett_confint", True):
        half = _bartlett_halfwidth(r, nobs, alpha)
    else:
        half = np.full(r.shape[0], stats.norm.ppf(1 - alpha / 2) / np.sqrt(nobs))
    # no band at lag 0, where the correlation is exactly 1
    plotted = lags[lags > 0]
    _assert_band(ax, plotted, half[plotted])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("lags", [10, 40])
@pytest.mark.parametrize("missing", ["none", "drop"])
def test_plot_acf_too_many_lags(lags, missing, close_figures):
    # unlike acf, the plot cannot use the lags that exist
    x = np.arange(10.0) % 3
    with pytest.raises(ValueError, match="smaller than the number of observations"):
        plot_acf(x, lags=lags, missing=missing)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("zero", [True, False])
@pytest.mark.parametrize("alpha", [0.05, None])
def test_plot_acf_auto_ylims(zero, alpha, close_figures):
    x = _ar1_series(20261207)
    nobs = x.shape[0]
    fig, ax = plt.subplots()

    plot_acf(x, ax=ax, lags=8, zero=zero, alpha=alpha, auto_ylims=True)

    r = _acf_direct(x, 8)
    lags = np.arange(not zero, 9)
    lower = min(0, r[lags].min())
    upper = max(0, r[lags].max())
    if alpha is not None:
        half = _bartlett_halfwidth(r, nobs, alpha)[lags]
        lower = min(lower, -half.max())
        upper = max(upper, half.max())
    assert_allclose(ax.get_ylim(), (1.25 * lower, 1.25 * upper), rtol=1e-8)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_acf_auto_ylims_positive(close_figures):
    # Without the band and without lag 0 every value is positive, and the
    # lower limit is still 0 rather than the smallest correlation
    x = _ar1_series(20261207, phi=0.95)
    fig, ax = plt.subplots()

    plot_acf(x, ax=ax, lags=4, zero=False, alpha=None, auto_ylims=True)

    r = _acf_direct(x, 4)
    assert r[1:].min() > 0.1
    assert_allclose(ax.get_ylim(), (0, 1.25 * r[1:].max()), atol=1e-12, rtol=1e-8)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_acf_style_kwargs(close_figures):
    x = _ar1_series(20261207)
    fig, ax = plt.subplots()

    plot_acf(
        x,
        ax=ax,
        lags=5,
        color="red",
        marker="s",
        markersize=9,
        title="My ACF",
        vlines_kwargs={"colors": "green"},
    )

    axhline, line = ax.lines
    # kwargs go to the line and to the line at 0, vlines_kwargs to the stems
    assert to_rgba(line.get_color()) == to_rgba("red")
    assert to_rgba(axhline.get_color()) == to_rgba("red")
    assert line.get_marker() == "s"
    assert line.get_markersize() == 9
    assert ax.get_title() == "My ACF"
    stems = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert_equal(stems[0].get_colors(), [to_rgba("green")])

    # gh-2369: the markers are not joined, unless asked for
    fig, ax = plt.subplots()
    plot_acf(x, ax=ax, lags=5, ls="-")
    assert ax.lines[-1].get_linestyle() == "-"


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("missing", ["drop", "conservative"])
def test_plot_acf_missing_values(missing, close_figures):
    x = _ar1_series(20261207)
    x[::13] = np.nan
    fig, ax = plt.subplots()

    plot_acf(x, ax=ax, lags=10, missing=missing)

    line = ax.lines[-1]
    if missing == "drop":
        # the autocorrelations of the observations that are not missing,
        # taken as contiguous
        expected = _acf_direct(x[~np.isnan(x)], 10)
    else:
        # the documented definition: nan-ops, with n the number of
        # observations that are not missing
        expected = stattools.acf(x, nlags=10, missing="conservative")
    assert_equal(line.get_xdata(), np.arange(11))
    assert_allclose(line.get_ydata(), expected, rtol=1e-8, atol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_acf_irregular(close_figures):
    # Just test that it runs.
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ar = np.r_[1.0, -0.9]
    ma = np.r_[1.0, 0.9]
    armaprocess = tsp.ArmaProcess(ar, ma)
    rs = np.random.RandomState(1234)
    acf = armaprocess.generate_sample(100, distrvs=rs.standard_normal)
    plot_acf(acf, ax=ax, lags=np.arange(1, 11))
    plot_acf(acf, ax=ax, lags=10, zero=False)
    plot_acf(acf, ax=ax, alpha=None, zero=False)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("form", [list, tuple])
@pytest.mark.parametrize("plot", [plot_acf, plot_pacf, plot_ccf, plot_pccf])
def test_plot_corr_sequence_default_lags(plot, form, close_figures):
    # The default lags depend on the number of observations, which was read
    # from x.shape: a list or a tuple of values raised an AttributeError
    rng = np.random.default_rng(20261207)
    x = rng.standard_normal(80)
    y = rng.standard_normal(80)
    args = (x,) if plot in (plot_acf, plot_pacf) else (x, y)
    fig, ax = plt.subplots()
    plot(*args, ax=ax)
    fig_seq, ax_seq = plt.subplots()

    plot(*(form(a.tolist()) for a in args), ax=ax_seq)

    # 80 observations: the lags 0, ..., ceil(10 * log10(80)) = 20, and from 1
    # for the partial cross-correlations
    first = 1 if plot is plot_pccf else 0
    line = ax_seq.lines[-1]
    assert_equal(line.get_xdata(), np.arange(first, 21))
    assert_allclose(line.get_ydata(), ax.lines[-1].get_ydata(), rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_pacf(close_figures):
    # Just test that it runs.
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ar = np.r_[1.0, -0.9]
    ma = np.r_[1.0, 0.9]
    armaprocess = tsp.ArmaProcess(ar, ma)
    rs = np.random.RandomState(1234)
    pacf = armaprocess.generate_sample(100, distrvs=rs.standard_normal)
    plot_pacf(pacf, ax=ax)
    plot_pacf(pacf, ax=ax, alpha=None)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_pacf_kwargs(close_figures):
    # Just test that it runs.
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ar = np.r_[1.0, -0.9]
    ma = np.r_[1.0, 0.9]
    armaprocess = tsp.ArmaProcess(ar, ma)
    rs = np.random.RandomState(1234)
    pacf = armaprocess.generate_sample(100, distrvs=rs.standard_normal)

    buff = BytesIO()
    plot_pacf(pacf, ax=ax)
    fig.savefig(buff, format="rgba")

    buff_linestyle = BytesIO()
    fig_linestyle = plt.figure()
    ax = fig_linestyle.add_subplot(111)
    plot_pacf(pacf, ax=ax, ls="-")
    fig_linestyle.savefig(buff_linestyle, format="rgba")

    buff_with_vlines = BytesIO()
    fig_with_vlines = plt.figure()
    ax = fig_with_vlines.add_subplot(111)
    vlines_kwargs = {"linestyles": "dashdot"}
    plot_pacf(pacf, ax=ax, vlines_kwargs=vlines_kwargs)
    fig_with_vlines.savefig(buff_with_vlines, format="rgba")

    buff.seek(0)
    buff_linestyle.seek(0)
    buff_with_vlines.seek(0)
    plain = buff.read()
    linestyle = buff_linestyle.read()
    with_vlines = buff_with_vlines.read()

    assert_(plain != linestyle)
    assert_(with_vlines != plain)
    assert_(linestyle != with_vlines)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_acf_kwargs(close_figures):
    # Just test that it runs.
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ar = np.r_[1.0, -0.9]
    ma = np.r_[1.0, 0.9]
    armaprocess = tsp.ArmaProcess(ar, ma)
    rs = np.random.RandomState(1234)
    acf = armaprocess.generate_sample(100, distrvs=rs.standard_normal)

    buff = BytesIO()
    plot_acf(acf, ax=ax)
    fig.savefig(buff, format="rgba")

    buff_with_vlines = BytesIO()
    fig_with_vlines = plt.figure()
    ax = fig_with_vlines.add_subplot(111)
    vlines_kwargs = {"linestyles": "dashdot"}
    plot_acf(acf, ax=ax, vlines_kwargs=vlines_kwargs)
    fig_with_vlines.savefig(buff_with_vlines, format="rgba")

    buff.seek(0)
    buff_with_vlines.seek(0)
    plain = buff.read()
    with_vlines = buff_with_vlines.read()

    assert_(with_vlines != plain)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_acf_missing(close_figures):
    # Just test that it runs.
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ar = np.r_[1.0, -0.9]
    ma = np.r_[1.0, 0.9]
    armaprocess = tsp.ArmaProcess(ar, ma)
    rs = np.random.RandomState(1234)
    acf = armaprocess.generate_sample(100, distrvs=rs.standard_normal)
    acf[::13] = np.nan

    buff = BytesIO()
    plot_acf(acf, ax=ax, missing="drop")
    fig.savefig(buff, format="rgba")
    buff.seek(0)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    buff_conservative = BytesIO()
    plot_acf(acf, ax=ax, missing="conservative")
    fig.savefig(buff_conservative, format="rgba")
    buff_conservative.seek(0)
    assert_(buff.read() != buff_conservative.read())


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_pacf_irregular(close_figures):
    # Just test that it runs.
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ar = np.r_[1.0, -0.9]
    ma = np.r_[1.0, 0.9]
    armaprocess = tsp.ArmaProcess(ar, ma)
    rs = np.random.RandomState(1234)
    pacf = armaprocess.generate_sample(100, distrvs=rs.standard_normal)
    plot_pacf(pacf, ax=ax, lags=np.arange(1, 11))
    plot_pacf(pacf, ax=ax, lags=10, zero=False)
    plot_pacf(pacf, ax=ax, alpha=None, zero=False)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "kwargs, lags",
    [
        pytest.param({}, np.arange(21), id="default"),
        pytest.param({"lags": 8}, np.arange(9), id="int"),
        pytest.param({"lags": 8, "zero": False}, np.arange(1, 9), id="int-no-zero"),
        pytest.param({"lags": [0, 2, 5]}, np.array([0, 2, 5]), id="list-zero"),
        pytest.param({"lags": [1, 3, 4]}, np.array([1, 3, 4]), id="list"),
        pytest.param({"lags": 8, "method": "yw"}, np.arange(9), id="yw"),
        pytest.param({"lags": 8, "method": "ols"}, np.arange(9), id="ols"),
        pytest.param({"lags": 8, "alpha": 0.2}, np.arange(9), id="alpha"),
        pytest.param({"lags": 8, "alpha": None}, np.arange(9), id="no-alpha"),
        pytest.param({"lags": 8, "use_vlines": False}, np.arange(9), id="no-vlines"),
    ],
)
def test_plot_pacf_values(kwargs, lags, close_figures):
    x = _ar1_series(20261207)
    nobs = x.shape[0]
    fig, ax = plt.subplots()

    assert plot_pacf(x, ax=ax, **kwargs) is fig

    method = kwargs.get("method", "ywm")
    nlags = lags.max()
    if method == "ols":
        p = _pacf_ols_direct(x, nlags)
    else:
        p = _pacf_yw_direct(x, nlags, adjusted=method == "yw")
    line = ax.lines[-1]
    assert_equal(line.get_xdata(), lags)
    assert_allclose(line.get_ydata(), p[lags], rtol=1e-8, atol=1e-12)
    assert line.get_marker() == "o"
    assert line.get_linestyle() == "None"
    assert ax.get_title() == "Partial Autocorrelation"
    assert_allclose(ax.get_ylim(), (-1, 1))

    if kwargs.get("use_vlines", True):
        _assert_stems(ax, lags, p[lags])
    else:
        assert len(ax.lines) == 1
        assert not [c for c in ax.collections if isinstance(c, LineCollection)]

    alpha = kwargs.get("alpha", 0.05)
    if alpha is None:
        assert not [c for c in ax.collections if not isinstance(c, LineCollection)]
        return
    # the standard error is 1 / sqrt(nobs) at every lag
    half = stats.norm.ppf(1 - alpha / 2) / np.sqrt(nobs)
    plotted = lags[lags > 0]
    _assert_band(ax, plotted, np.full(plotted.shape[0], half))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_ccf(close_figures):
    # Just test that it runs.
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ar = np.r_[1.0, -0.9]
    ma = np.r_[1.0, 0.9]
    armaprocess = tsp.ArmaProcess(ar, ma)
    rs = np.random.RandomState(1234)
    x1 = armaprocess.generate_sample(100, distrvs=rs.standard_normal)
    x2 = armaprocess.generate_sample(100, distrvs=rs.standard_normal)
    plot_ccf(x1, x2)
    plot_ccf(x1, x2, ax=ax, lags=10)
    plot_ccf(x1, x2, ax=ax)
    plot_ccf(x1, x2, ax=ax, alpha=None)
    plot_ccf(x1, x2, ax=ax, negative_lags=True)
    plot_ccf(x1, x2, ax=ax, adjusted=True)
    plot_ccf(x1, x2, ax=ax, fft=True)
    plot_ccf(x1, x2, ax=ax, title="CCF")
    plot_ccf(x1, x2, ax=ax, auto_ylims=True)
    plot_ccf(x1, x2, ax=ax, use_vlines=False)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("lags", [np.array([0, 2, 5]), np.arange(6), 6])
@pytest.mark.parametrize("negative_lags", [False, True])
@pytest.mark.parametrize("alpha", [None, 0.05])
@pytest.mark.parametrize("use_vlines", [False, True])
def test_plot_ccf_lag_artists(close_figures, lags, negative_lags, alpha, use_vlines):
    rng = np.random.default_rng(123)
    x = rng.standard_normal(50)
    y = rng.standard_normal(50)
    fig, ax = plt.subplots()

    plot_ccf(
        x,
        y,
        ax=ax,
        lags=lags,
        negative_lags=negative_lags,
        alpha=alpha,
        use_vlines=use_vlines,
    )

    expected_lags = np.arange(7) if np.isscalar(lags) else np.asarray(lags)
    expected_ccf = ccf(x, y, adjusted=False, fft=False, nlags=7)[expected_lags]
    plot_lags = -expected_lags if negative_lags else expected_lags

    line = ax.lines[-1]
    assert_equal(line.get_xdata(), plot_lags)
    assert_allclose(line.get_ydata(), expected_ccf)

    vlines = [coll for coll in ax.collections if isinstance(coll, LineCollection)]
    assert len(vlines) == int(use_vlines)
    if use_vlines:
        segments = vlines[0].get_segments()
        assert_equal(
            np.asarray(segments)[:, :, 0], np.column_stack((plot_lags, plot_lags))
        )
        assert_allclose(
            np.asarray(segments)[:, :, 1],
            np.column_stack((np.zeros(len(plot_lags)), expected_ccf)),
        )

    fill_collections = [
        coll for coll in ax.collections if not isinstance(coll, LineCollection)
    ]
    assert len(fill_collections) == int(alpha is not None)
    if alpha is not None:
        # The band runs from the lower to the upper bound, relative to the
        # correlation, at the plotted lags; the outer lags are widened by 0.5.
        confint = ccf(
            x, y, adjusted=False, fft=False, nlags=7, alpha=alpha, result_object=True
        ).confint[expected_lags]
        band_lags = plot_lags.astype(float)
        band_lags[np.argmin(band_lags)] -= 0.5
        band_lags[np.argmax(band_lags)] += 0.5
        expected_vertices = np.r_[
            np.column_stack((band_lags, confint[:, 0] - expected_ccf)),
            np.column_stack((band_lags, confint[:, 1] - expected_ccf)),
        ]
        vertices = fill_collections[0].get_paths()[0].vertices
        assert_allclose(
            np.unique(vertices, axis=0), np.unique(expected_vertices, axis=0)
        )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "kwargs, lags",
    [
        pytest.param({}, np.arange(21), id="default"),
        pytest.param({"lags": 8}, np.arange(9), id="int"),
        pytest.param({"lags": [0, 2, 5]}, np.array([0, 2, 5]), id="list"),
        pytest.param({"lags": 8, "adjusted": True}, np.arange(9), id="adjusted"),
        pytest.param({"lags": 8, "fft": True}, np.arange(9), id="fft"),
        pytest.param({"lags": 8, "negative_lags": True}, -np.arange(9), id="negative"),
        pytest.param({"lags": 8, "alpha": 0.2}, np.arange(9), id="alpha"),
        pytest.param({"lags": 8, "alpha": None}, np.arange(9), id="no-alpha"),
        pytest.param({"lags": 8, "title": "x leads y"}, np.arange(9), id="title"),
    ],
)
def test_plot_ccf_values(kwargs, lags, close_figures):
    x, y = _two_series(20261207)
    nobs = x.shape[0]
    fig, ax = plt.subplots()

    assert plot_ccf(x, y, ax=ax, **kwargs) is fig

    # the correlations are those of the non-negative lags, drawn at the signed
    # lags
    index = np.abs(lags)
    c = _ccf_direct(x, y, index.max(), adjusted=kwargs.get("adjusted", False))
    line = ax.lines[-1]
    assert_equal(line.get_xdata(), lags)
    assert_allclose(line.get_ydata(), c[index], rtol=1e-8, atol=1e-12)
    assert ax.get_title() == kwargs.get("title", "Cross-correlation")
    assert_allclose(ax.get_ylim(), (-1, 1))
    _assert_stems(ax, lags, c[index])

    alpha = kwargs.get("alpha", 0.05)
    if alpha is None:
        assert not [k for k in ax.collections if not isinstance(k, LineCollection)]
        return
    # unlike the autocorrelations, lag 0 has a band
    half = stats.norm.ppf(1 - alpha / 2) / np.sqrt(nobs)
    _assert_band(ax, lags, np.full(lags.shape[0], half))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("alpha", [0.05, None])
def test_plot_ccf_auto_ylims(alpha, close_figures):
    x, y = _two_series(20261207)
    fig, ax = plt.subplots()

    plot_ccf(x, y, ax=ax, lags=8, alpha=alpha, auto_ylims=True)

    c = _ccf_direct(x, y, 8)
    lower = min(0, c.min())
    upper = max(0, c.max())
    if alpha is not None:
        half = stats.norm.ppf(1 - alpha / 2) / np.sqrt(x.shape[0])
        lower = min(lower, -half)
        upper = max(upper, half)
    assert_allclose(ax.get_ylim(), (1.25 * lower, 1.25 * upper), rtol=1e-8)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_ccf_orthogonal_auto_ylims(close_figures):
    # The series are orthogonal, so that the correlation at lag 0 is exactly 0
    # and there is no band: the limits are not collapsed to 0
    x = np.tile([1.0, -1.0], 4)
    y = np.tile([1.0, 1.0, -1.0, -1.0], 2)
    assert x @ y == 0
    fig, ax = plt.subplots()

    plot_ccf(x, y, ax=ax, lags=[0], alpha=None, auto_ylims=True)

    assert_equal(ax.lines[-1].get_ydata(), [0.0])
    assert_allclose(ax.get_ylim(), (-1.25, 1.25))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_pccf(close_figures):
    # Just test that it runs.
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ar = np.r_[1.0, -0.9]
    ma = np.r_[1.0, 0.9]
    armaprocess = tsp.ArmaProcess(ar, ma)
    rs = np.random.RandomState(1234)
    x1 = armaprocess.generate_sample(100, distrvs=rs.standard_normal)
    x2 = armaprocess.generate_sample(100, distrvs=rs.standard_normal)
    plot_pccf(x1, x2)
    plot_pccf(x1, x2, ax=ax, lags=10)
    plot_pccf(x1, x2, ax=ax)
    plot_pccf(x1, x2, ax=ax, alpha=None)
    plot_pccf(x1, x2, ax=ax, alpha=None, auto_ylims=True)
    plot_pccf(x1, x2, ax=ax, title="PCCF")
    plot_pccf(x1, x2, ax=ax, auto_ylims=True)
    plot_pccf(x1, x2, ax=ax, use_vlines=False)
    plot_pccf(x1, x2, ax=ax, method="yw")
    plot_pccf(x1, x2, ax=ax, method="ywmle")
    plot_pccf(x1, x2, ax=ax, method="ols")


@pytest.mark.matplotlib
def test_plot_pccf_irregular_lags(close_figures):
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ar = np.r_[1.0, -0.9]
    ma = np.r_[1.0, 0.9]
    armaprocess = tsp.ArmaProcess(ar, ma)
    rs = np.random.RandomState(1234)
    x1 = armaprocess.generate_sample(100, distrvs=rs.standard_normal)
    x2 = armaprocess.generate_sample(100, distrvs=rs.standard_normal)

    lags = np.array([0, 1, 3, 5])
    plot_pccf(x1, x2, ax=ax, lags=lags, use_vlines=False)

    pccf_xy = pccf(x1, x2, nlags=lags.max())
    line = ax.lines[-1]
    expected_lags = lags[lags > 0]
    assert_equal(line.get_xdata(), expected_lags)
    assert_allclose(line.get_ydata(), pccf_xy[expected_lags - 1], atol=1e-14)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "kwargs, lags",
    [
        # lag 0 has no partial cross-correlation: the first lag is 1
        pytest.param({}, np.arange(1, 21), id="default"),
        pytest.param({"lags": 6}, np.arange(1, 7), id="int"),
        pytest.param({"lags": [0, 1, 3, 5]}, np.array([1, 3, 5]), id="list-zero"),
        pytest.param({"lags": [2, 4]}, np.array([2, 4]), id="list"),
        pytest.param(
            {"lags": [2, 4], "alpha": None}, np.array([2, 4]), id="list-no-alpha"
        ),
        pytest.param({"lags": 6, "method": "yw"}, np.arange(1, 7), id="yw"),
        pytest.param({"lags": 6, "method": "ols"}, np.arange(1, 7), id="ols"),
        pytest.param({"lags": 6, "alpha": 0.2}, np.arange(1, 7), id="alpha"),
        pytest.param({"lags": 6, "alpha": None}, np.arange(1, 7), id="no-alpha"),
        pytest.param({"lags": 6, "use_vlines": False}, np.arange(1, 7), id="no-vlines"),
        pytest.param({"lags": 6, "title": "x to y"}, np.arange(1, 7), id="title"),
    ],
)
def test_plot_pccf_values(kwargs, lags, close_figures):
    x, y = _two_series(20261207)
    nobs = x.shape[0]
    fig, ax = plt.subplots()

    assert plot_pccf(x, y, ax=ax, **kwargs) is fig

    nlags = lags.max()
    method = kwargs.get("method", "ywm")
    if method == "ols":
        p = _pccf_ols_direct(x, y, nlags)
    else:
        p = pccf(x, y, nlags=nlags, method=method)
        if method == "ywm":
            # at lag 1 nothing intervenes: the biased cross-covariance of x_t
            # and y_{t+1} over the standard deviations
            lag1 = (x - x.mean())[:-1] @ (y - y.mean())[1:] / nobs
            assert_allclose(p[0], lag1 / (x.std() * y.std()), rtol=1e-10)
    # the value for lag h is p[h - 1]
    line = ax.lines[-1]
    assert_equal(line.get_xdata(), lags)
    assert_allclose(line.get_ydata(), p[lags - 1], rtol=1e-8, atol=1e-12)
    assert line.get_marker() == "o"
    assert line.get_linestyle() == "None"
    assert ax.get_title() == kwargs.get("title", "Partial Cross-correlation")
    assert_allclose(ax.get_ylim(), (-1, 1))

    if kwargs.get("use_vlines", True):
        _assert_stems(ax, lags, p[lags - 1])
    else:
        assert len(ax.lines) == 1
        assert not [k for k in ax.collections if isinstance(k, LineCollection)]

    alpha = kwargs.get("alpha", 0.05)
    if alpha is None:
        assert not [k for k in ax.collections if not isinstance(k, LineCollection)]
        return
    half = stats.norm.ppf(1 - alpha / 2) / np.sqrt(nobs)
    _assert_band(ax, lags, np.full(lags.shape[0], half))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("alpha", [0.05, None])
def test_plot_pccf_auto_ylims(alpha, close_figures):
    x, y = _two_series(20261207)
    fig, ax = plt.subplots()

    plot_pccf(x, y, ax=ax, lags=6, alpha=alpha, auto_ylims=True)

    p = pccf(x, y, nlags=6)
    lower = min(0, p.min())
    upper = max(0, p.max())
    if alpha is not None:
        half = stats.norm.ppf(1 - alpha / 2) / np.sqrt(x.shape[0])
        lower = min(lower, -half)
        upper = max(upper, half)
    assert_allclose(ax.get_ylim(), (1.25 * lower, 1.25 * upper), rtol=1e-8)


def _as_form(a, form):
    if form == "list":
        return a.tolist()
    if form == "tuple":
        return tuple(a.tolist())
    if form == "series":
        index = pd.date_range("2000-01-01", periods=a.shape[0], freq="D")
        return pd.Series(a, index=index)
    if form == "frame":
        return pd.DataFrame({"v": a})
    if form == "column":
        return a[:, None]
    return a


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("form", ["list", "tuple", "series", "frame", "column"])
@pytest.mark.parametrize(
    "plot, name",
    [
        (plot_acf, "acf"),
        (plot_pacf, "pacf"),
        (plot_ccf, "ccf"),
        (plot_pccf, "pccf"),
    ],
)
def test_plot_corr_array_like(plot, name, form, close_figures):
    # x and y are array_like: the same drawing as for an ndarray, for a list, a
    # tuple, a Series, a one-column DataFrame and an (nobs, 1) array
    x, y = _two_series(20261207)
    args = (x,) if name in ("acf", "pacf") else (x, y)
    fig, ax = plt.subplots()
    plot(*args, ax=ax, lags=6)
    fig_form, ax_form = plt.subplots()
    plot(*(_as_form(a, form) for a in args), ax=ax_form, lags=6)

    line, line_form = ax.lines[-1], ax_form.lines[-1]
    assert_equal(line_form.get_xdata(), line.get_xdata())
    assert_allclose(line_form.get_ydata(), line.get_ydata(), rtol=1e-12)
    assert len(ax_form.collections) == len(ax.collections)


def _grid_data(nobs=80):
    x0, x1 = _two_series(20261207, nobs)
    rng = np.random.default_rng(20261209)
    x2 = 0.4 * np.r_[0.0, x1[:-1]] + rng.standard_normal(nobs)
    return np.column_stack([x0, x1, x2])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ["ndarray", "frame", "frame-varnames"])
@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="default"),
        pytest.param({"negative_lags": False}, id="positive-lags"),
        pytest.param({"zero": False, "alpha": 0.2}, id="no-zero"),
        pytest.param({"bartlett_confint": True}, id="bartlett"),
        pytest.param({"alpha": None}, id="no-alpha"),
        pytest.param({"adjusted": True, "fft": True}, id="adjusted-fft"),
    ],
)
def test_plot_accf_grid_panels(kind, kwargs, close_figures):
    data = _grid_data()
    nobs, m = data.shape
    nlags = 6
    if kind == "ndarray":
        x = data
        names = ["x[0]", "x[1]", "x[2]"]
        extra = {}
    else:
        x = pd.DataFrame(data, columns=["a", "b", "c"])
        names = ["a", "b", "c"]
        extra = {}
        if kind == "frame-varnames":
            # replaces the names of the columns
            names = ["u", "v", "w"]
            extra = {"varnames": names}
    fig = plt.figure()

    assert plot_accf_grid(x, fig=fig, lags=nlags, **kwargs, **extra) is fig

    alpha = kwargs.get("alpha", 0.05)
    adjusted = kwargs.get("adjusted", False)
    negative_lags = kwargs.get("negative_lags", True)
    assert len(fig.axes) == m * m
    for i in range(m):
        for j in range(m):
            ax = fig.axes[m * i + j]
            line = ax.lines[-1]
            if i == j:
                assert ax.get_title() == f"ACF({names[i]})"
                lags = np.arange(not kwargs.get("zero", True), nlags + 1)
                r = _acf_direct(data[:, i], nlags, adjusted)
                assert_equal(line.get_xdata(), lags)
                assert_allclose(line.get_ydata(), r[lags], rtol=1e-8, atol=1e-12)
                if alpha is not None:
                    if kwargs.get("bartlett_confint", False):
                        half = _bartlett_halfwidth(r, nobs, alpha)
                    else:
                        half = np.full(nlags + 1, stats.norm.ppf(1 - alpha / 2))
                        half /= np.sqrt(nobs)
                    _assert_band(ax, lags[lags > 0], half[lags[lags > 0]])
            else:
                assert ax.get_title() == f"CCF({names[i]}, {names[j]})"
                # below the diagonal the lags are shown as negative
                lags = np.arange(nlags + 1)
                shown = -lags if negative_lags and i > j else lags
                c = _ccf_direct(data[:, i], data[:, j], nlags, adjusted)
                assert_equal(line.get_xdata(), shown)
                assert_allclose(line.get_ydata(), c, rtol=1e-8, atol=1e-12)
                if alpha is not None:
                    half = stats.norm.ppf(1 - alpha / 2) / np.sqrt(nobs)
                    _assert_band(ax, shown, np.full(nlags + 1, half))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_accf_grid_new_figure(close_figures):
    data = _grid_data()[:, :2]

    fig = plot_accf_grid(data, lags=3)

    assert isinstance(fig, plt.Figure)
    assert [ax.get_title() for ax in fig.axes] == [
        "ACF(x[0])",
        "CCF(x[0], x[1])",
        "CCF(x[1], x[0])",
        "ACF(x[1])",
    ]
    # the single variable has no cross-correlations
    fig = plot_accf_grid(data[:, :1], lags=3)
    assert [ax.get_title() for ax in fig.axes] == ["ACF(x[0])"]


@pytest.mark.matplotlib
def test_plot_accf_grid(close_figures):
    # Just test that it runs.
    fig = plt.figure()

    ar = np.r_[1.0, -0.9]
    ma = np.r_[1.0, 0.9]
    armaprocess = tsp.ArmaProcess(ar, ma)
    rs = np.random.RandomState(1234)
    x = np.vstack(
        [
            armaprocess.generate_sample(100, distrvs=rs.standard_normal),
            armaprocess.generate_sample(100, distrvs=rs.standard_normal),
        ]
    ).T
    plot_accf_grid(x)
    plot_accf_grid(pd.DataFrame({"x": x[:, 0], "y": x[:, 1]}))
    plot_accf_grid(x, fig=fig, lags=10)
    plot_accf_grid(x, fig=fig)
    plot_accf_grid(x, fig=fig, negative_lags=False)
    plot_accf_grid(x, fig=fig, alpha=None)
    plot_accf_grid(x, fig=fig, adjusted=True)
    plot_accf_grid(x, fig=fig, fft=True)
    plot_accf_grid(x, fig=fig, auto_ylims=True)
    plot_accf_grid(x, fig=fig, use_vlines=False)


@pytest.mark.matplotlib
@pytest.mark.parametrize("form", ["list", "tuple"])
def test_plot_accf_grid_array_like(form, close_figures):
    # x is array_like: a nested list or tuple gives the grid of the array. It
    # raised an AttributeError, because the converted array was not used.
    rng = np.random.default_rng(20261207)
    data = rng.standard_normal((60, 3))
    data[1:, 1] += 0.7 * data[:-1, 0]
    nested = data.tolist() if form == "list" else tuple(map(tuple, data.tolist()))

    fig_array = plot_accf_grid(data, lags=4)
    fig = plot_accf_grid(nested, lags=4)

    assert len(fig.axes) == len(fig_array.axes) == 9
    for ax, ax_array in zip(fig.axes, fig_array.axes, strict=True):
        assert ax.get_title() == ax_array.get_title()
        assert_equal(ax.lines[-1].get_xdata(), ax_array.lines[-1].get_xdata())
        assert_allclose(
            ax.lines[-1].get_ydata(), ax_array.lines[-1].get_ydata(), rtol=1e-12
        )
    assert fig.axes[0].get_title() == "ACF(x[0])"
    assert fig.axes[1].get_title() == "CCF(x[0], x[1])"


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Matplotlib uses different backend in WASM"
)
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_month(close_figures):
    dta = elnino.load_pandas().data
    dta["YEAR"] = dta.YEAR.astype(int).apply(str)
    dta = dta.set_index("YEAR").T.unstack()
    dates = pd.to_datetime(
        ["-".join([x[1], x[0]]) for x in dta.index.values], format="%b-%Y"
    )

    # test dates argument
    month_plot(dta.values, dates=dates, ylabel="el nino")

    # test with a TimeSeries DatetimeIndex with no freq
    dta.index = pd.DatetimeIndex(dates)
    month_plot(dta)

    # w freq
    dta.index = pd.DatetimeIndex(dates, freq="MS")
    month_plot(dta)

    # test with a TimeSeries PeriodIndex
    dta.index = pd.PeriodIndex(dates, freq="M")
    month_plot(dta)


def _assert_season_lines(ax, values, means):
    # one black line per season, in the order of its observations, next to
    # each other on the horizontal axis, and a red line at the mean of the
    # season as long as the season, with the tick in the middle
    start = 0
    ticks = []
    assert len(ax.lines) == len(ax.collections) == len(values)
    seasons = zip(ax.lines, ax.collections, values, means, strict=True)
    for line, coll, vals, mean in seasons:
        count = len(vals)
        assert_equal(line.get_xdata(), np.arange(start, start + count))
        assert_allclose(line.get_ydata(), vals, rtol=1e-12)
        assert to_rgba(line.get_color()) == to_rgba("k")
        ((x0, y0), (x1, y1)) = coll.get_segments()[0]
        assert (x0, x1) == (start, start + count - 1)
        assert_allclose([y0, y1], [mean, mean], rtol=1e-12)
        assert_equal(coll.get_colors(), [to_rgba("r")])
        assert coll.get_linewidth()[0] == 3
        ticks.append(start + (count - 1) / 2)
        start += count
    assert_allclose(ax.get_xticks(), ticks)


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Matplotlib uses different backend in WASM"
)
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "form", ["period", "datetime", "array-dates", "list-str-dates"]
)
def test_month_plot_values(form, close_figures):
    # 30 months: January to June have three observations, July to December two
    rng = np.random.default_rng(20261207)
    values = 10 + rng.standard_normal(30)
    periods = pd.period_range("2020-01", periods=30, freq="M")
    series = pd.Series(values, index=periods, name="level")
    if form == "period":
        fig = month_plot(series, ylabel="level")
    elif form == "datetime":
        fig = month_plot(
            pd.Series(values, index=periods.to_timestamp(), name="level"),
            ylabel="level",
        )
    elif form == "array-dates":
        fig = month_plot(values, dates=periods.to_timestamp(), ylabel="level")
    else:
        fig = month_plot(
            values.tolist(), dates=[str(p) for p in periods], ylabel="level"
        )

    ax = fig.axes[0]
    month = np.asarray(periods.month)
    by_month = [values[month == m] for m in range(1, 13)]
    means = series.groupby(month).mean().to_numpy()
    _assert_season_lines(ax, by_month, means)
    fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]  # fmt: skip
    assert ax.get_ylabel() == "level"
    assert_allclose(ax.margins(), (0.1, 0.05))


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Matplotlib uses different backend in WASM"
)
@pytest.mark.thread_unsafe(reason="Uses matplotlib and changes LC_TIME")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "locale_name, may_oct_dec",
    [("C", ["May", "Oct", "Dec"]), ("de_DE.UTF-8", ["Mai", "Okt", "Dez"])],
    ids=["C", "de_DE"],
)
def test_plot_month_locale(close_figures, locale_name, may_oct_dec):
    index = pd.period_range("2000-01", periods=12, freq="M")
    data = pd.Series(np.arange(12), index=index)

    with ExitStack() as stack:
        try:
            stack.enter_context(calendar.different_locale(locale_name))
        except locale.Error:
            pytest.xfail(reason=f"Unsupported locale: {locale_name}")

        fig = month_plot(data)
        labels = [label.get_text() for label in fig.axes[0].get_xticklabels()]
        expected = [date(2000, month, 1).strftime("%b") for month in range(1, 13)]
        assert_equal(labels, expected)
        # month_plot and strftime get the names from the same place, so the
        # comparison above does not show that the locale was applied. Three
        # months have the same name in every variant of the locale (March is
        # "Mär" or "Mrz"). Newer macOS releases end some abbreviations with a
        # period ("Okt.").
        names = [labels[i].rstrip(".") for i in (4, 9, 11)]
        assert_equal(names, may_oct_dec)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("plot", [month_plot, quarter_plot])
def test_seasonal_plot_ylabel_name(plot, close_figures):
    # The name of a Series becomes the default y label after the
    # deprecation; until then there is no label and a FutureWarning
    freq = "M" if plot is month_plot else "Q"
    index = pd.period_range("2000-01", periods=12, freq=freq)
    x = pd.Series(np.arange(12.0), index=index, name="sales")
    with pytest.warns(FutureWarning, match=r"name of x \('sales'\)") as record:
        fig = plot(x)
    assert fig.axes[0].get_ylabel() == ""
    future = [w for w in record if issubclass(w.category, FutureWarning)]
    assert future[0].filename == __file__


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("plot", [month_plot, quarter_plot])
@pytest.mark.parametrize(
    "name, ylabel, expected",
    [("sales", "", ""), ("sales", "units", "units"), (None, None, "")],
    ids=["named-empty", "named-label", "unnamed"],
)
def test_seasonal_plot_ylabel_no_warning(
    plot, name, ylabel, expected, recwarn, close_figures
):
    freq = "M" if plot is month_plot else "Q"
    index = pd.period_range("2000-01", periods=12, freq=freq)
    x = pd.Series(np.arange(12.0), index=index, name=name)
    fig = plot(x, ylabel=ylabel)
    assert fig.axes[0].get_ylabel() == expected
    assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_seasonal_plot_sorts_within_season(close_figures):
    # each season must be plotted in index order, not in input order
    index = pd.PeriodIndex(["2020Q1", "2022Q1", "2021Q1"], freq="Q")
    series = pd.Series([1.0, 3.0, 2.0], index=index)

    fig = seasonal_plot(series.groupby(lambda x: x.quarter), ["Q1"])

    plotted = fig.axes[0].lines[0].get_ydata()
    assert_equal(plotted, [1.0, 2.0, 3.0])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("index", ["range", "datetime"])
@pytest.mark.parametrize(
    "plot, freq, nseasons",
    [(month_plot, "MS", 12), (quarter_plot, "QS", 4)],
    ids=["month", "quarter"],
)
def test_seasonal_plot_dates_with_series(plot, freq, nseasons, index, close_figures):
    # The dates replace the index of a pandas object: the values were aligned
    # on the dates and all of them were missing
    rng = np.random.default_rng(20261207)
    values = rng.standard_normal(4 * nseasons)
    dates = pd.date_range("2000-01-01", periods=4 * nseasons, freq=freq)
    series = pd.Series(values)
    if index == "datetime":
        series.index = dates

    fig = plot(series, dates=dates)

    lines = fig.axes[0].lines
    assert len(lines) == nseasons
    for season, line in enumerate(lines):
        assert_allclose(line.get_ydata(), values[season::nseasons], rtol=1e-14)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_quarter(close_figures):
    dta = macrodata.load_pandas().data
    dates = lmap(
        "Q".join,
        zip(dta.year.astype(int).apply(str), dta.quarter.astype(int).apply(str), strict=True),
    )
    # test dates argument
    quarter_plot(dta.unemp.values, dates)

    # test with a DatetimeIndex with no freq
    FREQ = "Q-OCT"
    dta = dta.set_axis(pd.PeriodIndex(dates, freq=FREQ))
    quarter_plot(dta.unemp, ylabel="unemp")

    # w freq
    # see pandas #6631
    dta.index = pd.PeriodIndex(dates, freq=FREQ).to_timestamp(freq=FREQ)
    quarter_plot(dta.unemp, ylabel="unemp")

    # w PeriodIndex
    dta.index = pd.PeriodIndex(dates, freq="Q")
    quarter_plot(dta.unemp, ylabel="unemp")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("form", ["period", "datetime", "dates"])
def test_quarter_plot_values(form, close_figures):
    dta = macrodata.load_pandas().data
    unemp = dta.unemp.to_numpy()
    quarter = dta.quarter.astype(int).to_numpy()
    dates = [
        f"{int(year)}Q{int(q)}" for year, q in zip(dta.year, dta.quarter, strict=True)
    ]
    periods = pd.PeriodIndex(dates, freq="Q")
    if form == "period":
        fig = quarter_plot(pd.Series(unemp, index=periods), ylabel="unemp")
    elif form == "datetime":
        series = pd.Series(unemp, index=periods.to_timestamp())
        fig = quarter_plot(series, ylabel="unemp")
    else:
        fig = quarter_plot(unemp, dates, ylabel="unemp")

    ax = fig.axes[0]
    by_quarter = [unemp[quarter == q] for q in range(1, 5)]
    means = dta.groupby("quarter")["unemp"].mean().to_numpy()
    # 1959Q1 to 2009Q3: the last quarter has one observation less
    assert [len(v) for v in by_quarter] == [51, 51, 51, 50]
    _assert_season_lines(ax, by_quarter, means)
    fig.canvas.draw()
    assert [t.get_text() for t in ax.get_xticklabels()] == ["q1", "q2", "q3", "q4"]
    assert ax.get_ylabel() == "unemp"


WASM_SKIP = pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Matplotlib uses different backend in WASM"
)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "plot, dates, labels, seasons",
    [
        pytest.param(
            month_plot,
            ["2020-01", "2020-02", "2020-03", "2020-04", "2020-05", "2020-06"],
            ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
            [1, 2, 3, 4, 5, 6],
            id="month-half-year",
            marks=WASM_SKIP,
        ),
        pytest.param(
            month_plot,
            ["2020-06", "2020-07", "2020-08", "2021-06", "2021-07", "2021-08"],
            ["Jun", "Jul", "Aug"],
            [6, 7, 8, 6, 7, 8],
            id="month-summer",
            marks=WASM_SKIP,
        ),
        pytest.param(
            quarter_plot,
            ["2020Q1", "2020Q2", "2020Q3"],
            ["q1", "q2", "q3"],
            [1, 2, 3],
            id="quarter-three",
        ),
        pytest.param(
            quarter_plot,
            ["2020Q2", "2020Q4", "2021Q2", "2021Q4"],
            ["q2", "q4"],
            [2, 4, 2, 4],
            id="quarter-even",
        ),
    ],
)
@pytest.mark.parametrize("pandas_input", [True, False])
def test_seasonal_plot_missing_seasons(
    plot, dates, labels, seasons, pandas_input, close_figures
):
    # Only the seasons with observations are plotted, with their own labels.
    # The labels of all the seasons raised a ValueError, since there were
    # fewer ticks than labels.
    values = np.arange(1.0, len(dates) + 1) ** 2
    freq = "M" if plot is month_plot else "Q"
    if pandas_input:
        fig = plot(pd.Series(values, index=pd.PeriodIndex(dates, freq=freq)))
    else:
        fig = plot(values, dates=dates)

    ax = fig.axes[0]
    fig.canvas.draw()
    assert [t.get_text() for t in ax.get_xticklabels()] == labels
    seasons = np.array(seasons)
    present = np.unique(seasons)
    assert len(ax.lines) == len(present)
    for line, season in zip(ax.lines, present, strict=True):
        assert_allclose(line.get_ydata(), values[seasons == season])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "plot, dates, labels, ticks, xdata",
    [
        pytest.param(
            month_plot,
            ["2020-06", "2020-07", "2020-08", "2021-06", "2021-07", "2021-08"],
            list(calendar.month_abbr)[1:],
            # every season is two wide; Jun-Aug are the 6th to 8th slots
            0.5 + 2 * np.arange(12),
            [[10, 11], [12, 13], [14, 15]],
            id="month-summer",
            marks=WASM_SKIP,
        ),
        pytest.param(
            quarter_plot,
            ["2020Q2", "2020Q4", "2021Q2", "2021Q4"],
            ["q1", "q2", "q3", "q4"],
            [0.5, 2.5, 4.5, 6.5],
            [[2, 3], [6, 7]],
            id="quarter-even",
        ),
        pytest.param(
            quarter_plot,
            ["2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1"],
            ["q1", "q2", "q3", "q4"],
            [0.5, 2, 3, 4],
            [[0, 1], [2], [3], [4]],
            id="quarter-all-present",
        ),
    ],
)
def test_seasonal_plot_all_seasons(plot, dates, labels, ticks, xdata, close_figures):
    # all_seasons=True keeps a slot for every season, as wide as the largest
    # season, empty for the seasons without observations
    values = np.arange(1.0, len(dates) + 1) ** 2
    freq = "M" if plot is month_plot else "Q"
    x = pd.Series(values, index=pd.PeriodIndex(dates, freq=freq))
    fig = plot(x, all_seasons=True)

    ax = fig.axes[0]
    fig.canvas.draw()
    assert [t.get_text() for t in ax.get_xticklabels()] == labels
    assert_allclose(ax.get_xticks(), ticks)
    assert len(ax.lines) == len(xdata)
    for line, x in zip(ax.lines, xdata, strict=True):
        assert_allclose(line.get_xdata(), x)


@pytest.mark.parametrize("plot", [month_plot, quarter_plot])
def test_seasonal_plot_all_seasons_bool(plot):
    freq = "M" if plot is month_plot else "Q"
    x = pd.Series([1.0, 2.0], index=pd.period_range("2020-01", periods=2, freq=freq))
    with pytest.raises(TypeError, match="all_seasons"):
        plot(x, all_seasons=np.array([True, False]))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_seasonal_plot(close_figures):
    rs = np.random.RandomState(1234)
    data = rs.randn(20, 12)
    data += 6 * np.sin(np.arange(12.0) / 11 * np.pi)[None, :]
    data = data.ravel()
    months = np.tile(np.arange(1, 13), (20, 1))
    months = months.ravel()
    df = pd.DataFrame([data, months], index=["data", "months"]).T
    grouped = df.groupby("months")["data"]
    labels = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    fig = seasonal_plot(grouped, labels)
    ax = fig.get_axes()[0]
    output = [tl.get_text() for tl in ax.get_xticklabels()]
    assert_equal(labels, output)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ["series", "frame"])
def test_seasonal_plot_values(kind, close_figures):
    # three seasons with 4, 2 and 3 observations, as (name, group) pairs
    sizes = [4, 2, 3]
    names = ["spring", "summer", "autumn"]
    rng = np.random.default_rng(20261207)
    values = [rng.standard_normal(size) for size in sizes]
    groups = []
    for size, vals in zip(sizes, values, strict=True):
        index = pd.period_range("2000-01", periods=size, freq="Y")
        group = pd.Series(vals, index=index)
        groups.append(group if kind == "series" else group.to_frame("v"))
    fig, ax = plt.subplots()

    assert seasonal_plot(zip(names, groups, strict=True), names, "units", ax) is fig

    _assert_season_lines(ax, values, [vals.mean() for vals in values])
    fig.canvas.draw()
    assert [t.get_text() for t in ax.get_xticklabels()] == names
    assert ax.get_ylabel() == "units"
    assert_allclose(ax.margins(), (0.1, 0.05))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "model_and_args",
    [(AutoReg, dict(lags=2)), (ARIMA, dict(order=(2, 0, 0)))],
)
@pytest.mark.parametrize("use_pandas", [True, False])
@pytest.mark.parametrize("alpha", [None, 0.10])
def test_predict_plot(use_pandas, model_and_args, alpha, close_figures):
    model, kwargs = model_and_args
    rs = np.random.RandomState(0)
    y = rs.standard_normal(1000)
    for i in range(2, 1000):
        y[i] += 1.8 * y[i - 1] - 0.9 * y[i - 2]
    y = y[100:]
    if use_pandas:
        index = pd.date_range("1960-1-1", freq="ME", periods=y.shape[0] + 24)
        start = index[index.shape[0] // 2]
        end = index[-1]
        y = pd.Series(y, index=index[:-24])
    else:
        start = y.shape[0] // 2
        end = y.shape[0] + 24
    res = model(y, **kwargs).fit()
    fig = plot_predict(res, start, end, alpha=alpha)
    assert isinstance(fig, plt.Figure)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("use_pandas", [True, False])
@pytest.mark.parametrize("alpha", [0.1, None])
@pytest.mark.parametrize("dynamic", [False, 10])
def test_plot_predict_values(use_pandas, alpha, dynamic, close_figures):
    y = _ar1_series(20261207, nobs=100, phi=0.7)
    if use_pandas:
        index = pd.date_range("1990-01-31", periods=y.shape[0] + 12, freq="ME")
        y = pd.Series(y, index=index[:-12])
        start, end = index[60], index[-1]
    else:
        start, end = 60, y.shape[0] + 11
    res = ARIMA(y, order=(1, 0, 0)).fit()
    fig, ax = plt.subplots()

    assert plot_predict(res, start, end, dynamic, alpha, ax) is fig

    pred = res.get_prediction(start=start, end=end, dynamic=dynamic)
    mean = np.asarray(pred.predicted_mean)
    assert mean.shape[0] == 52
    line = ax.lines[0]
    assert line.get_label() == "forecast"
    assert_allclose(line.get_ydata(), mean, rtol=1e-12)
    if not use_pandas:
        assert_equal(line.get_xdata(), np.arange(52))

    legend = [text.get_text() for text in ax.get_legend().get_texts()]
    if alpha is None:
        assert not ax.collections
        assert legend == ["forecast"]
        return
    assert legend == ["forecast", "90% confidence interval"]
    # a normal interval: the mean plus and minus z standard errors
    half = stats.norm.ppf(1 - alpha / 2) * np.asarray(pred.se_mean)
    vertices = ax.collections[0].get_paths()[0].vertices
    if use_pandas:
        xs = pd.PeriodIndex(pred.predicted_mean.index, freq="M").asi8
    else:
        xs = np.arange(52)
    expected = np.r_[
        np.column_stack((xs, mean - half)), np.column_stack((xs, mean + half))
    ]
    assert_allclose(np.unique(vertices, axis=0), np.unique(expected, axis=0), rtol=1e-8)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_pacf_small_sample(close_figures):
    idx = [pd.Timestamp.now() + pd.Timedelta(seconds=i) for i in range(10)]
    df = pd.DataFrame(index=idx, columns=["a"], data=list(range(10)))
    plot_pacf(df)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_predict_passes_alpha_to_conf_int(close_figures):

    from statsmodels.compat.matplotlib import MPL_LT_310

    if MPL_LT_310:
        from matplotlib.collections import PolyCollection

        COLLECTION_TYPE = PolyCollection
    else:
        from matplotlib.collections import FillBetweenPolyCollection

        COLLECTION_TYPE = FillBetweenPolyCollection
    import matplotlib.pyplot as plt

    # Create a small, reproducible time series
    rs = np.random.RandomState(98765432)
    data = rs.normal(size=100)

    model = ARIMA(data, order=(1, 0, 0))
    res = model.fit()

    # Create 0 predictions, one with a cust0m alpha
    plot0 = plot_predict(res)
    plot1 = plot_predict(res, alpha=0.32)

    for child in plot0.get_children():
        if isinstance(child, plt.Axes):
            axes0 = child
    for child in plot1.get_children():
        if isinstance(child, plt.Axes):
            axes1 = child

    for child in axes0.get_children():
        if isinstance(child, COLLECTION_TYPE):
            poly_coll_0 = child
    for child in axes1.get_children():
        if isinstance(child, COLLECTION_TYPE):
            poly_coll_1 = child

    vert_0 = poly_coll_0.get_paths()[0].vertices
    vert_1 = poly_coll_1.get_paths()[0].vertices

    loc = 15
    assert vert_1[loc, 0] == vert_0[loc, 0]
    spread_0 = vert_0[vert_0[:, 0] == loc, 1]
    spread_1 = vert_1[vert_1[:, 0] == loc, 1]
    # Check that the ratio of the CI's matched the expected value
    np.testing.assert_allclose(
        np.diff(spread_0) / np.diff(spread_1),
        stats.norm.ppf(0.025) / stats.norm.ppf(0.16),
    )


def get_elnino_stl():
    month_dict = {
        "JAN": 1,
        "FEB": 2,
        "MAR": 3,
        "APR": 4,
        "MAY": 5,
        "JUN": 6,
        "JUL": 7,
        "AUG": 8,
        "SEP": 9,
        "OCT": 10,
        "NOV": 11,
        "DEC": 12,
    }
    data = (
        elnino.load()
        .data.rename(columns=month_dict)
        .melt(id_vars=["YEAR"], var_name="month")
        .assign(day=1, date=lambda df: pd.to_datetime(df[["YEAR", "month", "day"]]))
        .drop(columns=["YEAR", "month", "day"])
        .set_index("date")
        .sort_index()
    )

    return STL(data, period=12, seasonal=53).fit()


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_seasonal_diagnostic_plot(close_figures):

    res = get_elnino_stl()
    labels = ["January", "February", "March", "November"]
    fig = seasonal_diagnostic_plot(
        res, period=12, subplots=[0, 1, 2, 10], labels=labels, nrows=2
    )

    assert isinstance(fig, plt.Figure)


def _assert_cycle_subseries(ax, res, period, p):
    # the cycle-subseries of position p are the observations p, p + period, ...
    seasonal = res.seasonal.iloc[p::period]
    resid = res.resid.iloc[p::period]
    mean = seasonal.mean()
    points, smooth = ax.lines
    assert points.get_marker() == "."
    assert_equal(points.get_xdata(), seasonal.index.to_numpy())
    assert_allclose(
        points.get_ydata(), (seasonal + resid - mean).to_numpy(), rtol=1e-10
    )
    assert_equal(smooth.get_xdata(), seasonal.index.to_numpy())
    assert_allclose(smooth.get_ydata(), (seasonal - mean).to_numpy(), rtol=1e-10)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "kwargs, periods, shape",
    [
        pytest.param(
            {"subplots": [0, 1, 2, 10], "nrows": 2}, [0, 1, 2, 10], (2, 2), id="list"
        ),
        # evenly spaced: floor(arange(7) * 12 / 7)
        pytest.param(
            {"subplots": 7, "nrows": 2}, [0, 1, 3, 5, 6, 8, 10], (2, 4), id="int"
        ),
        pytest.param({}, list(range(12)), (1, 12), id="default"),
        pytest.param(
            {"subplots": 5, "nrows": 3}, [0, 2, 4, 7, 9], (3, 2), id="int-rows"
        ),
        pytest.param(
            {"subplots": 5, "nrows": 2, "ncols": 4}, [0, 2, 4, 7, 9], (2, 4), id="ncols"
        ),
    ],
)
def test_seasonal_diagnostic_plot_values(kwargs, periods, shape, close_figures):
    res = get_elnino_stl()
    fig = seasonal_diagnostic_plot(res, period=12, **kwargs)

    axes = fig.get_axes()
    # the axes that are not needed are removed
    assert len(axes) == len(periods)
    assert axes[0].get_subplotspec().get_gridspec().get_geometry() == shape
    for ax, p in zip(axes, periods, strict=True):
        assert ax.get_title() == f"Cycle-subseries {p + 1}"
        assert ax.get_xlabel() == ""
        assert ax.get_ylabel() == ""
        _assert_cycle_subseries(ax, res, 12, p)
    # the plots share the axes
    for ax in axes[1:]:
        assert ax.get_shared_x_axes().joined(axes[0], ax)
        assert ax.get_shared_y_axes().joined(axes[0], ax)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_seasonal_diagnostic_plot_labels_and_figure(close_figures):
    res = get_elnino_stl()
    labels = ["January", "February", "March", "November"]

    fig = seasonal_diagnostic_plot(
        res, period=12, subplots=[0, 1, 2, 10], labels=labels, nrows=2
    )

    assert [ax.get_title() for ax in fig.get_axes()] == labels
    # the default size is 2 inches for each plot and 0.5 inch for the labels
    assert_allclose(fig.get_size_inches(), (4, 4.5))
    fig = seasonal_diagnostic_plot(res, period=12, subplots=4, figsize=(9, 3))
    assert_allclose(fig.get_size_inches(), (9, 3))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("nobs", [50, 59, 60, 61])
def test_seasonal_diagnostic_plot_last_cycle(nobs, close_figures):
    # A series that does not end with a complete cycle: the cycle-subseries of
    # the first positions have one more observation. They did not include the
    # last one.
    rng = np.random.default_rng(20261207)
    index = pd.date_range("2000-01-01", periods=nobs, freq="MS")
    y = pd.Series(
        np.sin(2 * np.pi * np.arange(nobs) / 12) + rng.standard_normal(nobs) / 5,
        index=index,
    )
    res = STL(y, period=12).fit()

    fig = seasonal_diagnostic_plot(res, period=12)

    position = np.arange(nobs) % 12
    for p, ax in enumerate(fig.get_axes()):
        points, smooth = ax.lines
        seasonal = res.seasonal.to_numpy()[position == p]
        resid = res.resid.to_numpy()[position == p]
        assert len(seasonal) == len(range(p, nobs, 12))
        assert_equal(points.get_xdata(), index[position == p].to_numpy())
        assert_allclose(
            points.get_ydata(), seasonal + resid - seasonal.mean(), rtol=1e-10
        )
        assert_allclose(smooth.get_ydata(), seasonal - seasonal.mean(), rtol=1e-10)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "decompose",
    [
        pytest.param(lambda y: STL(y, period=12).fit(), id="stl"),
        pytest.param(lambda y: seasonal_decompose(y, period=12), id="decompose"),
    ],
)
def test_seasonal_diagnostic_plot_array(decompose, close_figures):
    # The components of the decomposition of an array are arrays, which have no
    # iloc: this raised an AttributeError. The horizontal axes show the
    # positions in the series.
    nobs = 50
    rng = np.random.default_rng(20261207)
    y = np.sin(2 * np.pi * np.arange(nobs) / 12) + rng.standard_normal(nobs) / 5
    res = decompose(y)
    assert isinstance(res.seasonal, np.ndarray)

    periods = [0, 1, 5]
    fig = seasonal_diagnostic_plot(res, period=12, subplots=periods)

    position = np.arange(nobs) % 12
    assert len(fig.get_axes()) == 3
    for p, ax in zip(periods, fig.get_axes(), strict=True):
        points, smooth = ax.lines
        seasonal = res.seasonal[position == p]
        resid = res.resid[position == p]
        assert ax.get_title() == f"Cycle-subseries {p + 1}"
        assert_equal(points.get_xdata(), np.flatnonzero(position == p))
        # the residuals of seasonal_decompose are NaN at the ends
        assert_allclose(
            points.get_ydata(), seasonal + resid - seasonal.mean(), rtol=1e-10
        )
        assert_allclose(smooth.get_ydata(), seasonal - seasonal.mean(), rtol=1e-10)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("subplots", [1, 2, 7, 12])
@pytest.mark.parametrize("nrows", [1, 2, 7, 12])
def test_sdp_numbers(subplots, nrows, close_figures):
    res = get_elnino_stl()
    fig = seasonal_diagnostic_plot(res, period=12, subplots=subplots, nrows=nrows)
    assert isinstance(fig, plt.Figure)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_sdp_labels(close_figures):
    res = get_elnino_stl()

    # too few
    with pytest.raises(ValueError):
        labels = ["a", "b", "c"]
        _ = seasonal_diagnostic_plot(res, period=12, labels=labels)

    # too many
    with pytest.raises(ValueError):
        labels = range(13)
        _ = seasonal_diagnostic_plot(res, period=12, labels=labels)

    # just right
    labels = "abcdefghijkl"
    fig = seasonal_diagnostic_plot(res, period=12, labels=labels)
    assert isinstance(fig, plt.Figure)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_sdp_invalid_subplots(close_figures):
    res = get_elnino_stl()

    # too many
    with pytest.raises(ValueError):
        _ = seasonal_diagnostic_plot(res, period=12, subplots=13)

    # too many
    with pytest.raises(TypeError):
        sp = range(13)
        _ = seasonal_diagnostic_plot(res, period=12, subplots=sp)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "subplots, reference, periods",
    [
        (np.int64(4), 4, [0, 3, 6, 9]),
        (4.0, 4, [0, 3, 6, 9]),
        (np.array([0, 1, 2, 10]), [0, 1, 2, 10], [0, 1, 2, 10]),
        ([np.int64(0), np.int32(1), 2, 10], [0, 1, 2, 10], [0, 1, 2, 10]),
    ],
    ids=["int64", "float", "ndarray", "numpy-scalars"],
)
def test_sdp_int_like_subplots(subplots, reference, periods, close_figures):
    # A NumPy integer or an integral float is a number of subplots, and an
    # ndarray or a list of NumPy integers selects periods, as Python ints do
    res = get_elnino_stl()
    fig = seasonal_diagnostic_plot(res, period=12, subplots=subplots)
    expected = seasonal_diagnostic_plot(res, period=12, subplots=reference)
    axes = fig.get_axes()
    titles = [ax.get_title() for ax in axes]
    assert titles == [f"Cycle-subseries {p + 1}" for p in periods]
    for ax, ax_ref in zip(axes, expected.get_axes(), strict=True):
        lines = ax.get_lines()
        lines_ref = ax_ref.get_lines()
        assert len(lines) == len(lines_ref) == 2
        for line, line_ref in zip(lines, lines_ref, strict=True):
            assert_allclose(line.get_ydata(), line_ref.get_ydata(), rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "subplots, reference",
    [(True, 1), ([True, 2], [1, 2]), ([False, 2, True], [0, 2, 1])],
    ids=["True", "list-True", "list-False"],
)
def test_sdp_bool_subplots_deprecated(subplots, reference, close_figures):
    res = get_elnino_stl()
    expected = seasonal_diagnostic_plot(res, period=12, subplots=reference)
    with pytest.warns(FutureWarning, match="subplots of type bool is deprecated"):
        fig = seasonal_diagnostic_plot(res, period=12, subplots=subplots)
    for ax, ax_ref in zip(fig.get_axes(), expected.get_axes(), strict=True):
        assert ax.get_title() == ax_ref.get_title()
        for line, line_ref in zip(ax.get_lines(), ax_ref.get_lines(), strict=True):
            assert_allclose(line.get_ydata(), line_ref.get_ydata(), rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "subplots",
    [np.True_, [True, False], np.array([True, False])],
    ids=["np.True_", "list", "ndarray"],
)
def test_sdp_bool_subplots(subplots, close_figures):
    # Bools are not integers: np.True_ was never used, and a list or array of
    # bools only looks like a mask
    res = get_elnino_stl()
    with pytest.raises(TypeError, match="subplots must be either"):
        seasonal_diagnostic_plot(res, period=12, subplots=subplots)


@pytest.mark.matplotlib
@pytest.mark.parametrize("func", [plot_acf, plot_pacf])
@pytest.mark.parametrize("zero", [None, 2, "False", "", 0.0])
def test_plot_corr_zero_not_bool_warns(func, zero, close_figures):
    x = np.random.default_rng(20261224).standard_normal(50)
    with pytest.warns(FutureWarning, match="Passing zero of type") as record:
        fig = func(x, lags=5, zero=zero)
    assert len(record) == 1
    assert record[0].filename == __file__
    # converted as before: lag 0 is plotted only if bool(zero) is True
    assert len(fig.axes[0].lines[-1].get_xdata()) == (6 if zero else 5)


@pytest.mark.matplotlib
def test_plot_accf_grid_zero_not_bool_warns(close_figures):
    x = np.random.default_rng(20261224).standard_normal((50, 2))
    with pytest.warns(FutureWarning, match="Passing zero of type str") as record:
        plot_accf_grid(x, zero="no")
    assert {w.filename for w in record} == {__file__}


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("plot, freq", [(month_plot, "M"), (quarter_plot, "Q")])
def test_period_plot_dates_subset_deprecated(plot, freq, close_figures):
    # the values of a Series with a PeriodIndex at dates
    rng = np.random.default_rng(20261207)
    periods = pd.period_range("2020-01", periods=36, freq=freq)
    series = pd.Series(10 + rng.standard_normal(36), index=periods)
    dates = periods[-24:]
    expected = plot(series.loc[dates], ylabel="v").axes[0].lines
    with pytest.warns(FutureWarning, match="dates for a part of it is deprecated"):
        lines = plot(series, dates=dates, ylabel="v").axes[0].lines
    assert len(lines) == len(expected)
    for line, other in zip(lines, expected, strict=True):
        assert_allclose(line.get_ydata(), other.get_ydata(), rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("index", ["partial", "datetime", "default"])
def test_month_plot_dates_other_length(index, close_figures):
    # values at dates are not known from the index, as in 0.15.0
    periods = pd.period_range("2020-01", periods=36, freq="M")
    series = pd.Series(np.arange(36.0), index=periods)
    dates = periods[-24:]
    if index == "partial":
        series = series.iloc[:30]
    elif index == "datetime":
        series.index = periods.to_timestamp()
    else:
        series = series.reset_index(drop=True)
    with pytest.raises(ValueError, match="Length of values"):
        month_plot(series, dates=dates, ylabel="v")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "plot, nvar", [(plot_acf, 1), (plot_pacf, 1), (plot_ccf, 2), (plot_pccf, 2)]
)
def test_corr_plot_band_tiny_alpha(plot, nvar, close_figures):
    # 1 - alpha / 2 rounds to 1, and no band was drawn
    x = np.random.default_rng(2027010104).standard_normal((nvar, 100))
    fig = plot(*x, lags=1, alpha=1e-300)
    (path,) = fig.axes[0].collections[-1].get_paths()
    # R 4.6.2: qnorm(1e-300 / 2, lower.tail = FALSE) / sqrt(100)
    halfwidth = 3.70657878807721
    assert_allclose(path.vertices[:, 1].max(), halfwidth, rtol=1e-12)
    assert_allclose(path.vertices[:, 1].min(), -halfwidth, rtol=1e-12)
