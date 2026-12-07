from statsmodels.compat.pandas import MONTH_END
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
from scipy import stats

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
from statsmodels.tsa import arima_process as tsp
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import ccf, pccf

try:
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
except ImportError:
    pass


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
def test_seasonal_plot_sorts_within_season(close_figures):
    # each season must be plotted in index order, not in input order
    index = pd.PeriodIndex(["2020Q1", "2022Q1", "2021Q1"], freq="Q")
    series = pd.Series([1.0, 3.0, 2.0], index=index)

    fig = seasonal_plot(series.groupby(lambda x: x.quarter), ["Q1"])

    plotted = fig.axes[0].lines[0].get_ydata()
    assert_equal(plotted, [1.0, 2.0, 3.0])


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
    quarter_plot(dta.unemp)

    # w freq
    # see pandas #6631
    dta.index = pd.PeriodIndex(dates, freq=FREQ).to_timestamp(freq=FREQ)
    quarter_plot(dta.unemp)

    # w PeriodIndex
    dta.index = pd.PeriodIndex(dates, freq="Q")
    quarter_plot(dta.unemp)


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
        index = pd.date_range("1960-1-1", freq=MONTH_END, periods=y.shape[0] + 24)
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
    "subplots",
    [True, np.True_, [True, False], np.array([True, False])],
    ids=["True", "np.True_", "list", "ndarray"],
)
def test_sdp_bool_subplots(subplots, close_figures):
    # Bools are not integers: True was one subplot and [True, False] selected
    # periods 1 and 0
    res = get_elnino_stl()
    with pytest.raises(TypeError, match="subplots must be either"):
        seasonal_diagnostic_plot(res, period=12, subplots=subplots)
